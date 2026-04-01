"""
Interface graphique pour visualiser les agents en action.
Permet de jouer manuellement ou de regarder un agent jouer.
"""
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pygame
import argparse
import time
import numpy as np
from environments import LineWorld, GridWorld, TicTacToe, ColorPop
from agents import RandomAgent, TabularQLearning, DeepQLearning


# ── Palette ──────────────────────────────────────────────────────────────
BG          = (18,  20,  30)    # fond général
PANEL_DARK  = (28,  30,  45)   # panneau sombre
PANEL_LIGHT = (40,  44,  62)   # panneau clair
BORDER      = (70,  80, 120)   # contour panneaux
WHITE       = (240, 242, 255)
BLACK       = (10,  10,  15)
GRAY        = (110, 115, 140)
RED         = (230,  60,  60)
GREEN       = ( 60, 210,  90)
BLUE        = ( 60, 130, 230)
YELLOW      = (240, 210,  40)
DARK_BG     = ( 22,  24,  36)
ACCENT      = (100, 160, 255)   # bleu accent
GOLD        = (255, 200,  50)

# Couleurs jetons ColorPop (indice = id couleur grille)
COLORS = [
    ( 35,  38,  55),   # 0 = vide
    (220,  55,  55),   # 1 = Rouge
    ( 55, 200,  80),   # 2 = Vert
    ( 60, 130, 235),   # 3 = Bleu
    (235, 200,  35),   # 4 = Jaune
    (235, 115,  35),   # 5 = Orange
    (215, 215, 220),   # 6 = Blanc (joker)
    (175,  70, 215),   # 7 = Violet
]
COLOR_NAMES = ["", "Rouge", "Vert", "Bleu", "Jaune", "Orange", "Blanc", "Violet"]


def _draw_rounded_rect(surf, color, rect, radius=10, border=0, border_color=None):
    """Dessine un rectangle arrondi avec border optionnel."""
    pygame.draw.rect(surf, color, rect, border_radius=radius)
    if border and border_color:
        pygame.draw.rect(surf, border_color, rect, border, border_radius=radius)


def _draw_text(surf, text, font, color, rect, align='left'):
    """Affiche du texte centré ou aligné dans un Rect."""
    s = font.render(text, True, color)
    if align == 'center':
        r = s.get_rect(center=rect.center)
    elif align == 'right':
        r = s.get_rect(midright=rect.midright)
    else:
        r = s.get_rect(midleft=rect.midleft)
    surf.blit(s, r)
    return s.get_rect(topleft=r.topleft)


def _glow_circle(surf, color, center, radius, alpha=80):
    """Halo lumineux autour d'un cercle."""
    glow = pygame.Surface((radius * 4, radius * 4), pygame.SRCALPHA)
    for dr in range(radius, radius + 8):
        a = max(0, alpha - (dr - radius) * 12)
        pygame.draw.circle(glow, (*color, a), (radius * 2, radius * 2), dr, 2)
    surf.blit(glow, (center[0] - radius * 2, center[1] - radius * 2))



class GameViewer:
    """Visualiseur générique pour les environnements."""
    
    def __init__(self, env, agent=None, fps=2, human_vs_random=False):
        self.env = env
        self.agent = agent
        self.fps = fps
        self.human_vs_random = human_vs_random

        pygame.init()
        from environments import ColorPop as _CP
        if isinstance(env, _CP):
            screen_w, screen_h = 1060, 700
        else:
            screen_w, screen_h = 860, 660
        self.screen_w = screen_w
        self.screen_h = screen_h
        self.screen = pygame.display.set_mode((screen_w, screen_h))
        pygame.display.set_caption("ColorPop  ·  RL Project")
        self.clock = pygame.time.Clock()

        self.running = True
        self.paused  = False
        self.state   = None
        self.last_info = {}
        self.showdown_done   = False
        self.showdown_result = None
        self._initial_colorpop_grid = None
        self.last_step_delta = {}
        self.log_messages    = []   # historique des coups
        self.hover_cell      = None # (row, col) survolé
        self.hover_group     = set()

        # Tempo adversaire : 1 s entre le coup du joueur et le coup du random
        self.OPP_DELAY_MS      = 1000   # durée d'attente en millisecondes
        self.waiting_for_opp   = False  # True = en attente avant le coup adverse
        self.opp_wait_start    = 0      # timestamp pygame.time.get_ticks()

        # Mode autonome : sélecteur d'agent
        self.AGENT_OPTIONS    = [('Random', 'random'), ('DQN', 'dqn'), ('Tabular', 'tabular')]
        if isinstance(agent, DeepQLearning):
            self.agent_idx = 1
        elif isinstance(agent, TabularQLearning):
            self.agent_idx = 2
        else:
            self.agent_idx = 0
        self.selector_rects   = []       # Rects cliquables (calculés dans draw_colorpop)
        self.episode_start_ms = pygame.time.get_ticks()  # horodatage début de partie

        # Layout ColorPop
        self.colorpop_cell_size = 46
        self.colorpop_margin_x  = 20
        self.colorpop_margin_y  = 110
        self.colorpop_margin    = 20
        # Layout autres envs
        self.grid_cell_size = 82
        self.grid_margin    = 160
        self.ttt_cell_size  = 130
        self.ttt_margin     = 220
        self.line_cell_size = 70
        self.line_margin    = 180

        # Fonts
        self.f_title  = pygame.font.Font(None, 42)
        self.f_big    = pygame.font.Font(None, 34)
        self.f_med    = pygame.font.Font(None, 28)
        self.f_small  = pygame.font.Font(None, 23)
        self.f_tiny   = pygame.font.Font(None, 20)

    def _capture_colorpop_initial_state(self):
        """Capture la grille initiale pour comparer humain vs random."""
        if isinstance(self.env, ColorPop):
            self._initial_colorpop_grid = self.env.grid.copy()

    def _build_agent(self, agent_key: str):
        """Crée un agent selon la clé ('random', 'dqn', 'tabular')."""
        action_size = self.env.get_action_size()
        state_size  = self.env.get_state_size()
        if agent_key == 'dqn':
            ag = DeepQLearning(state_size, action_size, epsilon=0.0)
            base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            # Cherche le meilleur modèle disponible (v2 > 5k > défaut)
            model_path = None
            for fname in ('colorpop_dqn_v2_model.pkl', 'colorpop_dqn_5k_model.pkl', 'colorpop_dqn_model.pkl'):
                candidate = os.path.join(base, 'models', fname)
                if os.path.exists(candidate):
                    model_path = candidate
                    break
            if model_path and os.path.exists(model_path):
                try:
                    ag.load(model_path)
                    print(f"Modèle DQN chargé : {model_path}")
                except Exception:
                    pass
            return ag
        elif agent_key == 'tabular':
            return TabularQLearning(state_size, action_size, epsilon=0.0)
        return RandomAgent(action_size)

    def _run_colorpop_random_baseline(self):
        """Exécute un run random sur la même grille initiale et retourne les restants du joueur."""
        if not isinstance(self.env, ColorPop) or self._initial_colorpop_grid is None:
            return None

        baseline_env = ColorPop(
            height=self.env.height,
            width=self.env.width,
            num_colors=self.env.num_colors,
            white_ratio=self.env.white_ratio,
        )
        # Restaurer la grille ET les couleurs secrètes pour une comparaison équitable
        baseline_env.reset()  # initialise tous les attributs
        baseline_env.grid = self._initial_colorpop_grid.copy()
        baseline_env.player_secret   = self.env.player_secret
        baseline_env.opponent_secret = self.env.opponent_secret
        baseline_env.initial_secret_count = {
            1:  max(1, int(np.sum(baseline_env.grid == baseline_env.player_secret))),
            -1: max(1, int(np.sum(baseline_env.grid == baseline_env.opponent_secret))),
        }
        baseline_env.done = False

        baseline_agent = RandomAgent(baseline_env.get_action_size())
        state = baseline_env._get_state()

        while not baseline_env.done:
            legal_actions = baseline_env.get_legal_actions()
            if not legal_actions:
                break
            action = baseline_agent.select_action(state, legal_actions, training=False)
            state, _, _, _ = baseline_env.step(action)

        return int(np.sum(baseline_env.grid == baseline_env.player_secret))

    def _apply_action(self, action: int):
        if self.env.done:
            return
        # Bloquer les clics pendant le tempo adversaire
        if self.waiting_for_opp:
            return
        legal_actions = self.env.get_legal_actions()
        if legal_actions and action not in legal_actions:
            return

        if isinstance(self.env, ColorPop):
            # ── Tour du joueur seulement ; adversaire jouera après le délai ──
            pre_p = int(np.sum(self.env.grid == self.env.player_secret))   if self.env.player_secret   else 0
            self.state, _, done, info = self.env.step_player_only(action)
            self.last_info  = info or {}
            self.hover_group = set()
            post_p = int(np.sum(self.env.grid == self.env.player_secret)) if self.env.player_secret else 0
            dy = pre_p - post_p
            # On conserve juste le delta joueur ; l'adversaire n'a pas encore joué
            self.last_step_delta = {
                'your_removed': dy,
                'opp_removed':  0,
                'opp_played':   False,
                'opp_grp_size': 0,
                'opp_color':    None,
                'opp_color_name': '?',
                'opp_selfelim_delta': 0,
            }
            if dy:
                self.log_messages.append((f"Toi   → éliminé {dy} jeton(s)", ACCENT))
            self.log_messages = self.log_messages[-8:]

            if not done:
                # Lancer le compte à rebours pour le coup adverse
                self.waiting_for_opp = True
                self.opp_wait_start  = pygame.time.get_ticks()
            # Si la partie est finie dès le coup joueur (victoire immédiate), ne pas attendre
        else:
            self.state, _, _, info = self.env.step(action)
            self.last_info  = info or {}
            self.hover_group = set()

    def _trigger_opponent_turn(self):
        """Déclenche le coup de l'adversaire random après le délai."""
        pre_o            = int(np.sum(self.env.grid == self.env.opponent_secret)) if self.env.opponent_secret else 0
        pre_opp_selfelim = self.env.self_eliminated[-1]

        self.state, _, _, info = self.env.step_opponent_turn()
        self.last_info = info or {}

        post_o = int(np.sum(self.env.grid == self.env.opponent_secret)) if self.env.opponent_secret else 0
        do            = pre_o - post_o
        opp_played    = info.get('opp_played', False)
        opp_grp_size  = info.get('opp_last_group_size', 0)
        opp_color     = info.get('opp_last_color', None)
        opp_color_name = COLOR_NAMES[opp_color] if opp_color and opp_color < len(COLOR_NAMES) else str(opp_color)

        self.last_step_delta.update({
            'opp_removed':        do,
            'opp_played':         opp_played,
            'opp_grp_size':       opp_grp_size,
            'opp_color':          opp_color,
            'opp_color_name':     opp_color_name,
            'opp_selfelim_delta': self.env.self_eliminated[-1] - pre_opp_selfelim,
        })

        if opp_played:
            msg = f"Adv   → éliminé {opp_grp_size} jeton(s) [{opp_color_name}]"
            self.log_messages.append((msg, (255, 160, 80)))
        else:
            self.log_messages.append(("Adv   → ne peut pas jouer", GRAY))
        self.log_messages = self.log_messages[-8:]

        self.waiting_for_opp = False


    def _handle_human_key(self, event):
        """Gère les contrôles clavier en mode humain."""
        if isinstance(self.env, LineWorld):
            if event.key == pygame.K_LEFT:
                self._apply_action(0)
            elif event.key == pygame.K_RIGHT:
                self._apply_action(1)

        elif isinstance(self.env, GridWorld):
            key_to_action = {
                pygame.K_UP: 0,
                pygame.K_RIGHT: 1,
                pygame.K_DOWN: 2,
                pygame.K_LEFT: 3,
            }
            if event.key in key_to_action:
                self._apply_action(key_to_action[event.key])

    def _handle_human_click(self, pos):
        """Gère les clics souris en mode humain."""
        mx, my = pos

        if isinstance(self.env, TicTacToe):
            x0, y0 = self.ttt_margin, self.ttt_margin
            size = self.ttt_cell_size
            if x0 <= mx < x0 + 3 * size and y0 <= my < y0 + 3 * size:
                col = (mx - x0) // size
                row = (my - y0) // size
                action = int(row * 3 + col)
                self._apply_action(action)

        elif isinstance(self.env, ColorPop):
            x0 = self.colorpop_margin_x
            y0 = self.colorpop_margin_y
            size = self.colorpop_cell_size
            if x0 <= mx < x0 + self.env.width * size and y0 <= my < y0 + self.env.height * size:
                col = (mx - x0) // size
                row = (my - y0) // size
                action = int(row * self.env.width + col)
                self._apply_action(action)

    def _handle_selector_click(self, pos):
        """Change l'agent actif en mode autonome ColorPop via clic sur le sélecteur."""
        for idx, rect in enumerate(self.selector_rects):
            if rect.collidepoint(pos):
                if idx != self.agent_idx:
                    self.agent_idx = idx
                    agent_key = self.AGENT_OPTIONS[idx][1]
                    self.agent = self._build_agent(agent_key)
                    self.state = self.env.reset()
                    self.last_info = {}
                    self.log_messages = []
                    self.last_step_delta = {}
                    self.episode_start_ms = pygame.time.get_ticks()
                break

    def _get_end_message(self):
        """Retourne un message de fin de partie selon l'environnement."""
        if not self.env.done:
            return None

        if isinstance(self.env, LineWorld):
            if self.env.position == self.env.goal_pos:
                return "Victoire ! Objectif atteint"
            if hasattr(self.env, 'lose_pos') and self.env.position == self.env.lose_pos:
                return "Défaite"
            return "Partie terminée : timeout"

        if isinstance(self.env, GridWorld):
            if self.env.position == self.env.goal_pos:
                return "Victoire ! But atteint"
            if hasattr(self.env, 'lose_pos') and self.env.position == self.env.lose_pos:
                return "Défaite"
            return "Partie terminée : timeout"

        if isinstance(self.env, TicTacToe):
            winner = self.env._check_winner()
            if winner == 1:
                return "Victoire !"
            if winner == -1:
                return "Défaite"
            return "Match nul"

        if isinstance(self.env, ColorPop):
            r1   = int(np.sum(self.env.grid == self.env.player_secret))   if self.env.player_secret   else 0
            ropp = int(np.sum(self.env.grid == self.env.opponent_secret)) if self.env.opponent_secret else 0
            if r1 < ropp:
                return f"Victoire ! Restants: vous={r1}  adv={ropp}"
            elif r1 > ropp:
                return f"Défaite ! Restants: vous={r1}  adv={ropp}"
            else:
                s1   = self.env.self_eliminated[1]
                sopp = self.env.self_eliminated[-1]
                if s1 < sopp:
                    return f"Victoire (tiebreak) ! Auto-éliminés: vous={s1}  adv={sopp}"
                elif s1 > sopp:
                    return f"Défaite (tiebreak) ! Auto-éliminés: vous={s1}  adv={sopp}"
                else:
                    return f"Égalité parfaite ! Restants: {r1}"

        return "Partie terminée"
        
    def run(self):
        """Boucle principale."""
        self.state = self.env.reset()
        self.last_info = {}
        self.showdown_done = False
        self.showdown_result = None
        self.episode_start_ms = pygame.time.get_ticks()
        if self.human_vs_random and isinstance(self.env, ColorPop):
            self._capture_colorpop_initial_state()
        
        while self.running:
            self.handle_events()

            # ── Tempo adversaire ColorPop ─────────────────────────────────
            if self.waiting_for_opp and not self.env.done:
                elapsed = pygame.time.get_ticks() - self.opp_wait_start
                if elapsed >= self.OPP_DELAY_MS:
                    self._trigger_opponent_turn()
            
            if not self.paused and self.agent is not None:
                # L'agent joue automatiquement
                if not self.env.done:
                    legal_actions = self.env.get_legal_actions()
                    if legal_actions:
                        action = self.agent.select_action(self.state, legal_actions)
                        self.state, _, _, info = self.env.step(action)
                        self.last_info = info or {}
                        time.sleep(1.0 / self.fps)
                else:
                    # Redémarrer après une pause
                    time.sleep(2)
                    self.state = self.env.reset()
                    self.last_info = {}
                    self.showdown_done = False
                    self.showdown_result = None
                    self.episode_start_ms = pygame.time.get_ticks()
                    if self.human_vs_random and isinstance(self.env, ColorPop):
                        self._capture_colorpop_initial_state()

            if self.human_vs_random and isinstance(self.env, ColorPop):
                if self.env.done and not self.showdown_done:
                    random_remaining = self._run_colorpop_random_baseline()
                    human_remaining  = int(np.sum(self.env.grid == self.env.player_secret)) if self.env.player_secret else 0
                    self.showdown_result = {
                        'human_remaining':  human_remaining,
                        'random_remaining': random_remaining,
                    }
                    self.showdown_done = True
            
            self.draw()
            self.clock.tick(60)
        
        pygame.quit()
    
    def handle_events(self):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_SPACE:
                    self.paused = not self.paused
                elif event.key == pygame.K_r:
                    self.state = self.env.reset()
                    self.last_info = {}
                    self.showdown_done   = False
                    self.showdown_result = None
                    self.log_messages    = []
                    self.hover_group     = set()
                    self.waiting_for_opp = False
                    self.episode_start_ms = pygame.time.get_ticks()
                    if self.human_vs_random and isinstance(self.env, ColorPop):
                        self._capture_colorpop_initial_state()
                elif event.key == pygame.K_ESCAPE:
                    self.running = False
                elif self.agent is None and not self.paused:
                    self._handle_human_key(event)
            elif event.type == pygame.MOUSEMOTION:
                if isinstance(self.env, ColorPop) and not self.env.done and not self.waiting_for_opp:
                    self._update_colorpop_hover(event.pos)
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                if self.agent is not None and isinstance(self.env, ColorPop):
                    self._handle_selector_click(event.pos)
                if self.agent is None and not self.paused and not self.waiting_for_opp:
                    self._handle_human_click(event.pos)
    
    def _update_colorpop_hover(self, pos):
        mx, my = pos
        x0, y0 = self.colorpop_margin_x, self.colorpop_margin_y
        cs = self.colorpop_cell_size
        if x0 <= mx < x0 + self.env.width * cs and y0 <= my < y0 + self.env.height * cs:
            col = (mx - x0) // cs
            row = (my - y0) // cs
            if (row, col) != self.hover_cell:
                self.hover_cell = (row, col)
                cell = int(self.env.grid[row, col])
                wc   = getattr(self.env, 'white_color', None)
                if cell != 0 and cell != wc:
                    grp, _ = self.env._find_group_with_jokers(row, col)
                    self.hover_group = grp if len(grp) >= 2 else set()
                else:
                    self.hover_group = set()
        else:
            self.hover_cell  = None
            self.hover_group = set()

    def draw(self):
        self.screen.fill(BG)

        # ── Barre de titre ────────────────────────────────────────────────
        pygame.draw.rect(self.screen, PANEL_DARK, (0, 0, self.screen_w, 48))
        pygame.draw.line(self.screen, BORDER, (0, 48), (self.screen_w, 48), 1)
        title_map = {
            'ColorPop': 'ColorPop  —  Jeu de bulles 2 joueurs',
            'GridWorld': 'GridWorld  —  Navigation 2D',
            'TicTacToe': 'TicTacToe  —  Morpion vs Random',
            'LineWorld': 'LineWorld  —  Navigation 1D',
        }
        env_name = type(self.env).__name__
        title_txt = title_map.get(env_name, env_name)
        ts = self.f_title.render(title_txt, True, WHITE)
        self.screen.blit(ts, ts.get_rect(midleft=(14, 24)))

        # Mode badge
        mode = "HUMAIN" if self.agent is None else "AGENT"
        if self.paused:
            mode += "  ⏸"
        ms = self.f_small.render(mode, True, ACCENT)
        self.screen.blit(ms, ms.get_rect(midright=(self.screen_w - 14, 24)))

        # ── Contenu ───────────────────────────────────────────────────────
        if isinstance(self.env, ColorPop):
            self.draw_colorpop()
        elif isinstance(self.env, GridWorld):
            self.draw_gridworld()
        elif isinstance(self.env, TicTacToe):
            self.draw_tictactoe()
        elif isinstance(self.env, LineWorld):
            self.draw_lineworld()

        # ── Raccourcis clavier (hors ColorPop qui a son panneau) ──────────
        if not isinstance(self.env, ColorPop):
            ky = 58
            for txt in ["R  reset", "ESC  quitter", "ESPACE  pause"]:
                ks = self.f_tiny.render(txt, True, GRAY)
                self.screen.blit(ks, (14, ky))
                ky += 18

        # ── Message fin de partie ─────────────────────────────────────────
        end_msg = self._get_end_message()
        if end_msg:
            es = self.f_big.render(end_msg, True, GOLD)
            er = es.get_rect(center=(self.screen_w // 2, self.screen_h - 34))
            bg = pygame.Surface((er.width + 28, er.height + 12), pygame.SRCALPHA)
            bg.fill((0, 0, 0, 200))
            self.screen.blit(bg, (er.left - 14, er.top - 6))
            self.screen.blit(es, er)

        pygame.display.flip()
    
    def draw_colorpop(self):
        cs   = self.colorpop_cell_size
        gx   = self.colorpop_margin_x
        gy   = self.colorpop_margin_y
        wc   = getattr(self.env, 'white_color', None)
        grid_w = self.env.width  * cs
        grid_h = self.env.height * cs

        # ── Fond grille ───────────────────────────────────────────────────
        _draw_rounded_rect(self.screen, (14, 16, 26),
                           pygame.Rect(gx - 8, gy - 8, grid_w + 16, grid_h + 16),
                           radius=10, border=2, border_color=BORDER)

        # ── Jetons ───────────────────────────────────────────────────────
        for i in range(self.env.height):
            for j in range(self.env.width):
                x  = gx + j * cs
                y  = gy + i * cs
                ci = int(self.env.grid[i, j])

                base_color = COLORS[ci] if ci < len(COLORS) else GRAY
                r = pygame.Rect(x + 3, y + 3, cs - 6, cs - 6)

                if ci == 0:
                    # Case vide : petit point
                    pygame.draw.circle(self.screen, (30, 32, 48),
                                       r.center, cs // 8)
                    continue

                in_hover = (i, j) in self.hover_group

                # Halo hover
                if in_hover:
                    halo = pygame.Surface((cs, cs), pygame.SRCALPHA)
                    pygame.draw.ellipse(halo, (*base_color, 60), halo.get_rect())
                    self.screen.blit(halo, (x, y))

                # Disque principal
                pygame.draw.ellipse(self.screen, base_color, r)

                # Reflet (arc clair en haut)
                shine_r = pygame.Rect(r.x + r.w // 4, r.y + 2, r.w // 2, r.h // 3)
                shine_c = tuple(min(255, c + 70) for c in base_color)
                pygame.draw.ellipse(self.screen, shine_c, shine_r)

                # Joker : lettre W
                if ci == wc:
                    ws = self.f_tiny.render('W', True, (40, 40, 50))
                    self.screen.blit(ws, ws.get_rect(center=r.center))

                # Contour couleur secrète du joueur
                if ci == self.env.player_secret:
                    pygame.draw.ellipse(self.screen, WHITE, r, 3)

                # Contour hover (groupe survolé)
                if in_hover:
                    pygame.draw.ellipse(self.screen, GOLD, r, 2)

        # ── Label grille sous le titre ────────────────────────────────────
        subtitle = f"{self.env.height}×{self.env.width}  ·  {self.env.num_colors} couleurs"
        ss = self.f_tiny.render(subtitle, True, GRAY)
        self.screen.blit(ss, (gx, gy - 22))

        # ── Hover info ────────────────────────────────────────────────────
        if self.hover_group:
            info_txt = f"Groupe : {len(self.hover_group)} jeton(s)  — clic pour éliminer"
            ist = self.f_small.render(info_txt, True, GOLD)
            self.screen.blit(ist, ist.get_rect(midleft=(gx, gy + grid_h + 16)))

        # ══════════════════════════════════════════════════════════════════
        # ── PANNEAU LATÉRAL ───────────────────────────────────────────────
        px = gx + grid_w + 22
        pw = self.screen_w - px - 10
        cy = gy

        r1   = int(np.sum(self.env.grid == self.env.player_secret))   if self.env.player_secret   else 0
        ropp = int(np.sum(self.env.grid == self.env.opponent_secret)) if self.env.opponent_secret else 0
        sc      = self.env.player_secret or 1
        sc_rgb  = COLORS[sc] if sc < len(COLORS) else GRAY
        sc_name = COLOR_NAMES[sc] if sc < len(COLOR_NAMES) else str(sc)
        init1   = self.env.initial_secret_count[1]

        # ── Bloc TOI / Sélecteur agent (h=185) ──────────────────────────
        if self.agent is not None:
            # ── Mode autonome : sélecteur d'agent compact ─────────────────
            sel_h = 32 + len(self.AGENT_OPTIONS) * 32 + 10   # ~136px
            _draw_rounded_rect(self.screen, (22, 30, 50),
                               pygame.Rect(px, cy, pw, sel_h), radius=10,
                               border=2, border_color=ACCENT)
            pygame.draw.rect(self.screen, ACCENT,
                             pygame.Rect(px, cy, pw, 30), border_radius=10)
            _draw_text(self.screen, "  AGENT", self.f_med, BLACK,
                       pygame.Rect(px, cy, pw, 30))

            self.selector_rects = []
            for idx, (label, _) in enumerate(self.AGENT_OPTIONS):
                ry = cy + 32 + idx * 32
                item_rect = pygame.Rect(px + 6, ry + 2, pw - 12, 28)
                self.selector_rects.append(item_rect)
                selected = (idx == self.agent_idx)
                bg_col = (40, 55, 95) if selected else (28, 32, 50)
                bc_col = ACCENT if selected else BORDER
                _draw_rounded_rect(self.screen, bg_col, item_rect, radius=5,
                                   border=1, border_color=bc_col)
                bx, by = item_rect.x + 12, item_rect.centery
                pygame.draw.circle(self.screen, ACCENT if selected else GRAY, (bx, by), 5)
                if selected:
                    pygame.draw.circle(self.screen, WHITE, (bx, by), 3)
                lbl_col = WHITE if selected else GRAY
                ls = self.f_small.render(label, True, lbl_col)
                self.screen.blit(ls, (item_rect.x + 24, item_rect.centery - ls.get_height() // 2))

            cy += sel_h + 8

        # ── Bloc TOI (toujours affiché) ───────────────────────────────────
        _draw_rounded_rect(self.screen, (30, 34, 55),
                           pygame.Rect(px, cy, pw, 185), radius=10,
                           border=2, border_color=sc_rgb)
        pygame.draw.rect(self.screen, sc_rgb,
                         pygame.Rect(px, cy, pw, 36), border_radius=10)

        # En mode autonome le label indique l'agent, sinon "TOI"
        if self.agent is not None:
            agent_label = self.AGENT_OPTIONS[self.agent_idx][0]
            elapsed_s = (pygame.time.get_ticks() - self.episode_start_ms) / 1000.0
            toi_title = f"  {agent_label}   ·   {elapsed_s:.0f}s"
        else:
            toi_title = "  TOI"
        _draw_text(self.screen, toi_title, self.f_big, BLACK,
                   pygame.Rect(px, cy, pw, 36))

        # Disque + nom couleur secrète
        disc_cx, disc_cy = px + 24, cy + 60
        pygame.draw.circle(self.screen, sc_rgb, (disc_cx, disc_cy), 16)
        pygame.draw.circle(self.screen, WHITE,  (disc_cx, disc_cy), 16, 2)
        ns = self.f_big.render(sc_name, True, sc_rgb)
        self.screen.blit(ns, (px + 48, disc_cy - 10))

        # Barre de progression restants
        bar_y = cy + 92
        bar_w = pw - 20
        ratio = r1 / max(1, init1)
        _draw_rounded_rect(self.screen, (50, 55, 75),
                           pygame.Rect(px + 10, bar_y, bar_w, 14), radius=6)
        fill_w = max(4, int(bar_w * ratio))
        _draw_rounded_rect(self.screen, sc_rgb,
                           pygame.Rect(px + 10, bar_y, fill_w, 14), radius=6)
        rs = self.f_small.render(f"Restants : {r1} / {init1}", True, WHITE)
        self.screen.blit(rs, (px + 10, bar_y + 18))

        # Auto-éliminés
        aes = self.f_small.render(f"Auto-éliminés : {self.env.self_eliminated[1]}",
                                  True, (160, 170, 200))
        self.screen.blit(aes, (px + 10, bar_y + 40))

        # Delta ce tour
        dy = self.last_step_delta.get('your_removed', 0)
        if dy:
            ds = self.f_small.render(f"↓ Ce tour : -{dy}", True, GREEN)
            self.screen.blit(ds, (px + 10, bar_y + 62))

        cy += 195

        # ── Bloc ADVERSAIRE (h=185) ───────────────────────────────────────
        opp_border = (200, 80, 80)
        opp_played   = self.last_step_delta.get('opp_played', False)
        opp_grp_size = self.last_step_delta.get('opp_grp_size', 0)
        opp_cname    = self.last_step_delta.get('opp_color_name', '?')
        opp_cid      = self.last_step_delta.get('opp_color', None)
        opp_crgb     = COLORS[opp_cid] if opp_cid and opp_cid < len(COLORS) else GRAY

        # En-tête : orange pendant le compte-à-rebours, rouge si vient de jouer, gris sinon
        if self.waiting_for_opp:
            header_opp_col = (200, 140, 30)
        else:
            header_opp_col = opp_border if opp_played else (80, 80, 90)

        _draw_rounded_rect(self.screen, (45, 25, 30),
                           pygame.Rect(px, cy, pw, 185), radius=10,
                           border=2, border_color=header_opp_col)
        pygame.draw.rect(self.screen, header_opp_col,
                         pygame.Rect(px, cy, pw, 36), border_radius=10)
        _draw_text(self.screen, "  ADVERSAIRE (random)", self.f_med, WHITE,
                   pygame.Rect(px, cy, pw, 36))

        # ── Compte à rebours ─────────────────────────────────────────────
        if self.waiting_for_opp:
            elapsed_ms  = pygame.time.get_ticks() - self.opp_wait_start
            remaining_s = max(0.0, (self.OPP_DELAY_MS - elapsed_ms) / 1000.0)
            cd_txt = f"Adversaire joue dans  {remaining_s:.1f} s…"
            cds = self.f_med.render(cd_txt, True, (255, 200, 60))
            self.screen.blit(cds, cds.get_rect(midleft=(px + 12, cy + 55)))
            # Barre de progression (orange qui se vide)
            bar_w2 = pw - 20
            ratio2  = max(0.0, 1.0 - elapsed_ms / self.OPP_DELAY_MS)
            _draw_rounded_rect(self.screen, (60, 45, 20),
                               pygame.Rect(px + 10, cy + 78, bar_w2, 10), radius=4)
            fill2 = max(4, int(bar_w2 * ratio2))
            _draw_rounded_rect(self.screen, (220, 140, 40),
                               pygame.Rect(px + 10, cy + 78, fill2, 10), radius=4)
            rs2 = self.f_small.render(f"Restants adv : {ropp}", True, (255, 180, 180))
            self.screen.blit(rs2, (px + 14, cy + 100))
            aes2 = self.f_small.render(f"Auto-éliminés : {self.env.self_eliminated[-1]}",
                                       True, (160, 170, 200))
            self.screen.blit(aes2, (px + 14, cy + 126))
        else:
            # Couleur cachée
            qs = self.f_big.render("Couleur : ???", True, GRAY)
            self.screen.blit(qs, (px + 14, cy + 46))

            rs2 = self.f_small.render(f"Restants : {ropp}", True, (255, 180, 180))
            self.screen.blit(rs2, (px + 14, cy + 82))

            aes2 = self.f_small.render(f"Auto-éliminés : {self.env.self_eliminated[-1]}",
                                       True, (160, 170, 200))
            self.screen.blit(aes2, (px + 14, cy + 108))

            # Dernier coup adversaire — toujours visible
            if opp_played:
                pygame.draw.circle(self.screen, opp_crgb, (px + 22, cy + 148), 10)
                pygame.draw.circle(self.screen, WHITE,    (px + 22, cy + 148), 10, 2)
                ds2 = self.f_small.render(
                    f"A joué : {opp_grp_size} jeton(s) {opp_cname}", True, (255, 170, 80))
                self.screen.blit(ds2, (px + 38, cy + 140))
                do = self.last_step_delta.get('opp_removed', 0)
                if do:
                    ds3 = self.f_tiny.render(f"(dont {do} de sa couleur secrète)", True, (200, 120, 80))
                    self.screen.blit(ds3, (px + 14, cy + 162))
            else:
                if self.last_step_delta:
                    ds2 = self.f_small.render("Aucun coup possible", True, GRAY)
                else:
                    ds2 = self.f_small.render("En attente du 1er coup…", True, GRAY)
                self.screen.blit(ds2, (px + 14, cy + 140))

        cy += 195

        # ── Journal des coups ─────────────────────────────────────────────
        if self.log_messages:
            _draw_rounded_rect(self.screen, PANEL_DARK,
                               pygame.Rect(px, cy, pw, 14 + len(self.log_messages) * 20),
                               radius=8, border=1, border_color=BORDER)
            for k, (msg, col) in enumerate(self.log_messages):
                ls = self.f_tiny.render(msg, True, col)
                self.screen.blit(ls, (px + 8, cy + 6 + k * 20))
            cy += 14 + len(self.log_messages) * 20 + 8

        # ── Raccourcis ────────────────────────────────────────────────────
        keys = [("R", "reset"), ("ESC", "quitter")]
        kx = px
        for key, label in keys:
            ks = self.f_tiny.render(f"[{key}] {label}", True, GRAY)
            self.screen.blit(ks, (kx, self.screen_h - 28))
            kx += ks.get_width() + 18

        # ── Résultat duel ─────────────────────────────────────────────────
        if self.human_vs_random and self.showdown_result is not None:
            hr  = self.showdown_result['human_remaining']
            rr  = self.showdown_result['random_remaining']
            clr = GREEN if hr <= rr else RED
            label = f"Vous : {hr} restants  vs  Random : {rr} restants"
            _draw_rounded_rect(self.screen, (15, 15, 15),
                               pygame.Rect(px, cy, pw, 48), radius=8,
                               border=2, border_color=clr)
            dls = self.f_med.render(label, True, clr)
            self.screen.blit(dls, dls.get_rect(center=(px + pw // 2, cy + 24)))

    
    def draw_gridworld(self):
        cs  = self.grid_cell_size
        mx0 = self.grid_margin
        my0 = 80
        gw  = self.env.width  * cs
        gh  = self.env.height * cs
        _draw_rounded_rect(self.screen, PANEL_DARK,
                           pygame.Rect(mx0 - 8, my0 - 8, gw + 16, gh + 16),
                           radius=8, border=2, border_color=BORDER)
        for i in range(self.env.height):
            for j in range(self.env.width):
                x, y = mx0 + j * cs, my0 + i * cs
                r    = pygame.Rect(x + 3, y + 3, cs - 6, cs - 6)
                if (i, j) in self.env.obstacles:
                    c = (30, 32, 48)
                elif (i, j) == self.env.goal_pos:
                    c = GREEN
                elif hasattr(self.env, 'lose_pos') and (i, j) == self.env.lose_pos:
                    c = RED
                elif (i, j) == self.env.position:
                    c = ACCENT
                else:
                    c = PANEL_LIGHT
                _draw_rounded_rect(self.screen, c, r, radius=6)
                if (i, j) == self.env.goal_pos:
                    ls = self.f_med.render('G', True, BLACK)
                    self.screen.blit(ls, ls.get_rect(center=r.center))
                elif hasattr(self.env, 'lose_pos') and (i, j) == self.env.lose_pos:
                    ls = self.f_med.render('X', True, WHITE)
                    self.screen.blit(ls, ls.get_rect(center=r.center))
                elif (i, j) == self.env.position:
                    ls = self.f_med.render('A', True, WHITE)
                    self.screen.blit(ls, ls.get_rect(center=r.center))

    
    def draw_tictactoe(self):
        cs  = self.ttt_cell_size
        mx0 = self.ttt_margin
        my0 = 100
        _draw_rounded_rect(self.screen, PANEL_DARK,
                           pygame.Rect(mx0 - 6, my0 - 6, 3 * cs + 12, 3 * cs + 12),
                           radius=10, border=2, border_color=BORDER)
        for i in range(3):
            for j in range(3):
                x, y = mx0 + j * cs, my0 + i * cs
                r    = pygame.Rect(x + 4, y + 4, cs - 8, cs - 8)
                _draw_rounded_rect(self.screen, PANEL_LIGHT, r, radius=8,
                                   border=1, border_color=BORDER)
                val = self.env.board[i, j]
                if val == 1:
                    p1 = (x + 22, y + 22)
                    p2 = (x + cs - 22, y + cs - 22)
                    p3 = (x + cs - 22, y + 22)
                    p4 = (x + 22, y + cs - 22)
                    pygame.draw.line(self.screen, ACCENT, p1, p2, 6)
                    pygame.draw.line(self.screen, ACCENT, p3, p4, 6)
                elif val == -1:
                    pygame.draw.circle(self.screen, RED,
                                       r.center, cs // 2 - 18, 6)

    
    def draw_lineworld(self):
        cs   = self.line_cell_size
        mx0  = self.line_margin
        cy   = self.screen_h // 2 - cs // 2
        total_w = self.env.size * cs
        _draw_rounded_rect(self.screen, PANEL_DARK,
                           pygame.Rect(mx0 - 6, cy - 6, total_w + 12, cs + 12),
                           radius=10, border=2, border_color=BORDER)
        # Flèche de connexion
        pygame.draw.line(self.screen, BORDER,
                         (mx0, cy + cs // 2), (mx0 + total_w, cy + cs // 2), 2)
        for i in range(self.env.size):
            x = mx0 + i * cs
            r = pygame.Rect(x + 4, cy + 4, cs - 8, cs - 8)
            if i == self.env.goal_pos:
                c = GREEN
            elif hasattr(self.env, 'lose_pos') and i == self.env.lose_pos:
                c = RED
            elif i == self.env.position:
                c = ACCENT
            else:
                c = PANEL_LIGHT
            _draw_rounded_rect(self.screen, c, r, radius=8)
            label = ''
            if i == self.env.goal_pos:
                label = 'G'
            elif hasattr(self.env, 'lose_pos') and i == self.env.lose_pos:
                label = 'X'
            elif i == self.env.position:
                label = 'A'
            if label:
                ls = self.f_med.render(label, True, WHITE if c != GREEN else BLACK)
                self.screen.blit(ls, ls.get_rect(center=r.center))
        # Légende
        ky = cy + cs + 20
        for txt, col in [("A = agent", ACCENT), ("G = goal", GREEN), ("X = lose", RED)]:
            ks = self.f_small.render(txt, True, col)
            self.screen.blit(ks, (mx0, ky))
            ky += 22
        ins = self.f_small.render("← → pour se déplacer", True, GRAY)
        self.screen.blit(ins, (mx0, ky))



def main():
    parser = argparse.ArgumentParser(description='Visualiser un agent en jeu')
    parser.add_argument('--env', type=str, default='colorpop',
                       help='Environnement à visualiser')
    parser.add_argument('--agent', type=str, default='random',
                       help='Agent à utiliser (random, tabular, dqn, human, human_vs_random)')
    parser.add_argument('--fps', type=int, default=2,
                       help='Vitesse de jeu (coups par seconde)')
    parser.add_argument('--model', type=str, default=None,
                       help='Chemin vers un modèle entraîné à charger')
    
    args = parser.parse_args()
    
    # Créer l'environnement
    envs = {
        'lineworld': LineWorld(),
        'gridworld': GridWorld(),
        'tictactoe': TicTacToe(),
        'colorpop': ColorPop()
    }
    
    env = envs.get(args.env.lower())
    if env is None:
        print(f"Environnement inconnu: {args.env}")
        return
    
    # Créer l'agent
    agent = None
    human_vs_random = args.agent.lower() == 'human_vs_random'
    if args.agent.lower() not in ['human', 'human_vs_random']:
        state_size = env.get_state_size()
        action_size = env.get_action_size()
        
        if args.agent.lower() == 'random':
            agent = RandomAgent(action_size)
        elif args.agent.lower() == 'tabular':
            agent = TabularQLearning(state_size, action_size, epsilon=0.0)
            if args.model:
                agent.load(args.model)
        elif args.agent.lower() == 'dqn':
            agent = DeepQLearning(state_size, action_size, epsilon=0.0)
            if args.model:
                agent.load(args.model)
        else:
            print(f"Agent inconnu: {args.agent}")
            return
        
        print(f"🎮 Visualisation: {args.agent.upper()} sur {args.env.upper()}")
        if args.model:
            print(f"📦 Modèle chargé: {args.model}")
    else:
        if human_vs_random and not isinstance(env, ColorPop):
            print("Le mode human_vs_random est disponible uniquement pour ColorPop")
            return
        print(f"🎮 Visualisation: {args.agent.upper()} sur {args.env.upper()}")
    
    # Lancer le viewer
    viewer = GameViewer(env, agent, fps=args.fps, human_vs_random=human_vs_random)
    viewer.run()


if __name__ == "__main__":
    main()
