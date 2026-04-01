"""
ColorPop: Jeu de puzzle 2 joueurs avec jetons de couleur et jokers blancs.

But du jeu
----------
Chaque joueur a une **couleur secrète**. L'objectif est de faire disparaître
le plus possible de jetons de VOTRE couleur secrète de la grille.

Victoire immédiate : tous les jetons de votre couleur secrète sont éliminés.

Fin de partie : plus aucun groupe (≥2) ne peut être formé.
  → Gagnant = le joueur avec le moins de jetons de sa couleur secrète restants.
  → Égalité : gagne celui qui a lui-même éliminé le MOINS de sa propre couleur
    (il vaut mieux que l'adversaire élimine vos jetons à votre place).

Règles d'un tour
----------------
- Sélectionnez un groupe de jetons adjacents de la même couleur (≥2 jetons).
- Adjacence : verticale ou horizontale uniquement (pas de diagonale).
- Les jetons BLANCS sont des jokers : ils rejoignent n'importe quel groupe adjacent.
- Le groupe entier est éliminé ; on ne peut pas en conserver une partie.
- La grille initiale garantit au plus 5 jetons de même couleur connectés orthogonalement
  (jokers exclus). La gravité peut créer de plus grands groupes en cours de partie ;
  ceux-ci restent jouables normalement.
"""
import numpy as np
from .base_env import BaseEnvironment
from typing import Set, Tuple, Optional


class ColorPop(BaseEnvironment):
    """Environnement ColorPop 2-joueurs avec couleur secrète et jokers blancs."""

    def __init__(self, height: int = 10, width: int = 10, num_colors: int = 5,
                 white_ratio: float = 0.08, max_group_size: int = 5):
        super().__init__()
        self.height = height
        self.width = width
        self.num_colors = num_colors
        self.white_color = num_colors + 1   # identifiant des jetons jokers
        self.white_ratio = white_ratio
        self.max_group_size = max_group_size  # groupes > cette taille sont non jouables

        # État courant (initialisé dans reset)
        self.grid: Optional[np.ndarray] = None
        self.player_secret: Optional[int] = None    # couleur secrète joueur 1
        self.opponent_secret: Optional[int] = None  # couleur secrète joueur -1
        self.current_player: int = 1

        # Tiebreaker : jetons de SA propre couleur secrète éliminés par soi-même
        self.self_eliminated: dict = {1: 0, -1: 0}
        # Compte initial pour normaliser l'état
        self.initial_secret_count: dict = {1: 1, -1: 1}
        self.done: bool = False

    # ------------------------------------------------------------------
    # Cycle de vie
    # ------------------------------------------------------------------

    def reset(self) -> np.ndarray:
        """Génère une nouvelle grille et assigne les couleurs secrètes."""
        total = self.height * self.width
        n_white = max(1, int(total * self.white_ratio))

        # Grille pleine de jetons colorés
        grid_flat = np.random.randint(1, self.num_colors + 1,
                                      size=total, dtype=np.int8)
        # Quelques jokers blancs
        white_pos = np.random.choice(total, size=n_white, replace=False)
        grid_flat[white_pos] = self.white_color
        self.grid = grid_flat.reshape(self.height, self.width)
        self._fix_oversized_groups()   # garantit max max_group_size jetons de même couleur connectés

        # Deux couleurs secrètes distinctes
        colors = np.random.permutation(self.num_colors) + 1
        self.player_secret = int(colors[0])
        self.opponent_secret = int(colors[1])

        self.current_player = 1
        self.self_eliminated = {1: 0, -1: 0}
        self.initial_secret_count = {
            1:  max(1, int(np.sum(self.grid == self.player_secret))),
            -1: max(1, int(np.sum(self.grid == self.opponent_secret))),
        }
        self.done = False
        self.opp_last_action     = None
        self.opp_last_group_size = 0
        self.opp_last_color      = None
        return self._get_state()

    # ------------------------------------------------------------------

    def step(self, action: int):
        """Joueur 1 joue `action`, puis l'adversaire random joue automatiquement."""
        if self.done:
            raise RuntimeError("Episode terminé. Appelez reset().")

        # --- Tour joueur 1 -------------------------------------------
        state, reward, done, info = self._play_one_turn(action, player=1)
        if done:
            return state, float(reward), True, info

        # --- Tour adversaire random -----------------------------------
        opp_legal = self._get_legal_actions_for_all()
        self.opp_last_action      = None   # reset
        self.opp_last_group_size  = 0
        self.opp_last_color       = None

        if opp_legal:
            opp_action = int(np.random.choice(opp_legal))
            self.opp_last_action = opp_action
            # Taille du groupe joué
            r_opp, c_opp = divmod(opp_action, self.width)
            grp, grp_color = self._find_group_with_jokers(r_opp, c_opp)
            self.opp_last_group_size = len(grp)
            self.opp_last_color      = grp_color

            _, _, done_after_opp, _ = self._play_one_turn(opp_action, player=-1)
            if done_after_opp:
                self.done = True
                end_reward = self._compute_end_reward()
                return self._get_state(), float(end_reward), True, self._make_info()

        # Fin si plus aucun groupe valide
        if not self._any_valid_group():
            self.done = True
            end_reward = self._compute_end_reward()
            return self._get_state(), float(end_reward), True, self._make_info()

        return self._get_state(), float(reward), False, self._make_info()

    # ------------------------------------------------------------------
    # API pour le GUI : tours séparés (joueur puis adversaire avec délai)
    # ------------------------------------------------------------------

    def step_player_only(self, action: int):
        """Joue uniquement le tour du joueur 1. L'adversaire ne joue PAS encore."""
        if self.done:
            raise RuntimeError("Episode terminé. Appelez reset().")
        state, reward, done, info = self._play_one_turn(action, player=1)
        self.done = done
        return state, float(reward), done, info

    def step_opponent_turn(self):
        """
        Joue le tour de l'adversaire random.
        À appeler après step_player_only().
        Retourne (state, end_reward_or_0, done, info).
        """
        if self.done:
            return self._get_state(), 0.0, True, self._make_info()

        opp_legal = self._get_legal_actions_for_all()
        self.opp_last_action     = None
        self.opp_last_group_size = 0
        self.opp_last_color      = None

        if opp_legal:
            opp_action = int(np.random.choice(opp_legal))
            self.opp_last_action = opp_action
            r_opp, c_opp = divmod(opp_action, self.width)
            grp, grp_color = self._find_group_with_jokers(r_opp, c_opp)
            self.opp_last_group_size = len(grp)
            self.opp_last_color      = grp_color

            _, _, done_after_opp, _ = self._play_one_turn(opp_action, player=-1)
            if done_after_opp:
                self.done = True
                end_reward = self._compute_end_reward()
                return self._get_state(), float(end_reward), True, self._make_info()

        if not self._any_valid_group():
            self.done = True
            end_reward = self._compute_end_reward()
            return self._get_state(), float(end_reward), True, self._make_info()

        return self._get_state(), 0.0, False, self._make_info()

    # ------------------------------------------------------------------
    # Mécanique interne
    # ------------------------------------------------------------------

    def _play_one_turn(self, action: int, player: int):
        """Exécute le coup `action` pour `player`. Retourne (state, reward, done, info)."""
        if action < 0 or action >= self.get_action_size():
            return self._get_state(), -1.0, False, {'illegal_move': True}

        row, col = divmod(action, self.width)
        cell = int(self.grid[row, col])

        # Impossible de cliquer sur une case vide ou directement un joker
        if cell == 0 or cell == self.white_color:
            return self._get_state(), -1.0, False, {'illegal_move': True}

        group, _ = self._find_group_with_jokers(row, col)
        if len(group) < 2:
            return self._get_state(), -1.0, False, {'illegal_move': True}

        # Jetons de sa propre couleur secrète dans le groupe (tiebreaker)
        secret = self.player_secret if player == 1 else self.opponent_secret
        own_secret_in_group = sum(1 for (r, c) in group
                                  if int(self.grid[r, c]) == secret)

        # Éliminer le groupe et appliquer la gravité
        for r, c in group:
            self.grid[r, c] = 0
        self._apply_gravity()

        # Mise à jour tiebreaker
        self.self_eliminated[player] += own_secret_in_group

        # Victoire immédiate si plus aucun jeton de la couleur secrète du joueur
        remaining_secret = int(np.sum(self.grid == secret))
        if remaining_secret == 0:
            self.done = True
            reward = 1.0 if player == 1 else -1.0
            return self._get_state(), reward, True, self._make_info()

        # ── Reward shaping intermédiaire (uniquement pour le joueur 1) ──
        # +0.1 par jeton de sa propre couleur secrète éliminé dans ce groupe
        # -0.05 par jeton de sa propre couleur éliminé par l'adversaire (via opp_secret)
        shaped_reward = 0.0
        if player == 1 and own_secret_in_group > 0:
            init = float(self.initial_secret_count[1])
            shaped_reward = 0.1 * own_secret_in_group / max(1.0, init)

        return self._get_state(), shaped_reward, False, self._make_info()

    # ------------------------------------------------------------------

    def _compute_end_reward(self) -> float:
        """Récompense finale pour le joueur 1 (fin sans victoire immédiate)."""
        r1   = int(np.sum(self.grid == self.player_secret))
        ropp = int(np.sum(self.grid == self.opponent_secret))

        if r1 < ropp:
            return 1.0
        elif r1 > ropp:
            return -1.0
        else:
            # Égalité : gagne celui qui a lui-même éliminé le moins de sa couleur
            s1   = self.self_eliminated[1]
            sopp = self.self_eliminated[-1]
            if s1 < sopp:
                return 1.0
            elif s1 > sopp:
                return -1.0
            else:
                return 0.0

    # ------------------------------------------------------------------
    # Groupes avec jokers
    # ------------------------------------------------------------------

    def _find_group_with_jokers(self, start_row: int, start_col: int):
        """
        Groupe connexe depuis (start_row, start_col) :
        jetons de même couleur + jokers blancs adjacents connectés.
        Retourne (set_of_cells, color).
        """
        target_color = int(self.grid[start_row, start_col])
        if target_color == 0 or target_color == self.white_color:
            return set(), 0

        visited: Set[Tuple[int, int]] = set()
        stack = [(start_row, start_col)]

        while stack:
            r, c = stack.pop()
            if (r, c) in visited:
                continue
            if not (0 <= r < self.height and 0 <= c < self.width):
                continue
            cell = int(self.grid[r, c])
            if cell == 0:
                continue
            if cell != target_color and cell != self.white_color:
                continue

            visited.add((r, c))
            stack.extend([(r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)])

        return visited, target_color

    # ------------------------------------------------------------------

    def _any_valid_group(self) -> bool:
        """True s'il reste au moins un groupe de taille ≥2."""
        checked: Set[Tuple[int, int]] = set()
        for i in range(self.height):
            for j in range(self.width):
                cell = int(self.grid[i, j])
                if cell == 0 or cell == self.white_color:
                    continue
                if (i, j) in checked:
                    continue
                group, _ = self._find_group_with_jokers(i, j)
                for pos in group:
                    checked.add(pos)
                if len(group) >= 2:
                    return True
        return False

    # ------------------------------------------------------------------

    def _get_legal_actions_for_all(self) -> list:
        """
        Toutes les actions légales : cases colorées (non-vide, non-joker)
        appartenant à un groupe ≥2. Les deux joueurs peuvent jouer n'importe quel groupe.
        """
        legal = []
        checked: Set[Tuple[int, int]] = set()

        for i in range(self.height):
            for j in range(self.width):
                cell = int(self.grid[i, j])
                if cell == 0 or cell == self.white_color:
                    continue
                if (i, j) in checked:
                    continue

                group, _ = self._find_group_with_jokers(i, j)
                for pos in group:
                    checked.add(pos)

                if len(group) >= 2:
                    for r, c in group:
                        # Seules les cases non-joker sont des actions cliquables
                        if int(self.grid[r, c]) != self.white_color:
                            legal.append(r * self.width + c)

        return legal

    def get_legal_actions(self) -> list:
        """Actions légales (identiques pour les deux joueurs)."""
        return self._get_legal_actions_for_all()

    # ------------------------------------------------------------------
    # Gravité
    # ------------------------------------------------------------------

    def _apply_gravity(self):
        """Fait tomber les jetons (les vides remontent en haut de colonne)."""
        for col in range(self.width):
            column = self.grid[:, col]
            non_zero = column[column != 0]
            self.grid[:, col] = np.concatenate([
                np.zeros(self.height - len(non_zero), dtype=np.int8),
                non_zero
            ])

    def _find_pure_group(self, start_row: int, start_col: int) -> Set[Tuple[int, int]]:
        """
        Groupe connexe orthogonal d'une MÊME couleur stricte (sans fusion joker).
        Utilisé uniquement pour la contrainte de génération.
        """
        target = int(self.grid[start_row, start_col])
        visited: Set[Tuple[int, int]] = set()
        stack = [(start_row, start_col)]
        while stack:
            r, c = stack.pop()
            if (r, c) in visited:
                continue
            if not (0 <= r < self.height and 0 <= c < self.width):
                continue
            if int(self.grid[r, c]) != target:
                continue
            visited.add((r, c))
            stack.extend([(r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)])
        return visited

    def _fix_oversized_groups(self):
        """
        Recolore des jetons pour garantir qu'aucun groupe pur de même couleur
        (connexité orthogonale, jokers exclus) ne dépasse max_group_size cellules.
        Appelé une fois après la génération de la grille.
        """
        for _ in range(self.height * self.width * 2):
            found = False
            visited: Set[Tuple[int, int]] = set()
            for i in range(self.height):
                for j in range(self.width):
                    if (i, j) in visited:
                        continue
                    color = int(self.grid[i, j])
                    if color == 0 or color == self.white_color:
                        continue
                    group = self._find_pure_group(i, j)
                    for pos in group:
                        visited.add(pos)
                    if len(group) <= self.max_group_size:
                        continue
                    # Cellule intérieure : le plus de voisins de même couleur
                    best_cell, best_score = None, -1
                    for pos in group:
                        r0, c0 = pos
                        score = sum(
                            1 for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
                            if 0 <= r0 + dr < self.height and 0 <= c0 + dc < self.width
                            and int(self.grid[r0 + dr, c0 + dc]) == color
                        )
                        if score > best_score:
                            best_score, best_cell = score, pos
                    r, c = best_cell
                    # Couleur de remplacement : éviter les couleurs déjà adjacentes
                    neighbor_colors = {
                        int(self.grid[r + dr, c + dc])
                        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
                        if 0 <= r + dr < self.height and 0 <= c + dc < self.width
                    }
                    choices = [x for x in range(1, self.num_colors + 1)
                               if x != color and x not in neighbor_colors]
                    if not choices:
                        choices = [x for x in range(1, self.num_colors + 1) if x != color]
                    self.grid[r, c] = np.int8(np.random.choice(choices))
                    found = True
                    break
                if found:
                    break
            if not found:
                break

    # ------------------------------------------------------------------
    # État
    # ------------------------------------------------------------------

    def _get_state(self) -> np.ndarray:
        """
        Vecteur d'état :
        - grille one-hot (0=vide, 1..N=couleurs, N+1=blanc) → H×W×(N+2)
        - couleur secrète du joueur (one-hot, N features)
        - jetons de couleur secrète restants   (ratio sur count initial)
        - jetons de couleur secrète auto-éliminés (ratio sur count initial)
        - masque d'actions (-1 interdit / +1 autorisé)
        """
        num_channels = self.num_colors + 2   # vide + N couleurs + blanc
        state = np.zeros((self.height, self.width, num_channels), dtype=np.float32)
        for i in range(self.height):
            for j in range(self.width):
                state[i, j, int(self.grid[i, j])] = 1.0
        grid_features = state.flatten()

        # One-hot couleur secrète joueur
        pc = np.zeros(self.num_colors, dtype=np.float32)
        if self.player_secret is not None:
            pc[self.player_secret - 1] = 1.0

        init = float(self.initial_secret_count[1])
        remaining = float(np.sum(self.grid == self.player_secret)) / init
        self_elim = float(self.self_eliminated[1]) / init

        action_mask = self.get_action_mask()

        return np.concatenate([
            grid_features, pc,
            [remaining], [self_elim],
            action_mask
        ])

    # ------------------------------------------------------------------
    # Tailles et utilitaires
    # ------------------------------------------------------------------

    def get_state_size(self) -> int:
        num_channels = self.num_colors + 2
        grid_size   = self.height * self.width * num_channels
        secret_feat = self.num_colors   # one-hot couleur secrète
        counters    = 2                 # remaining + self_eliminated
        mask_size   = self.get_action_size()
        return grid_size + secret_feat + counters + mask_size

    def get_action_size(self) -> int:
        return self.height * self.width

    def _make_info(self) -> dict:
        r1   = int(np.sum(self.grid == self.player_secret))   if self.player_secret   else 0
        ropp = int(np.sum(self.grid == self.opponent_secret)) if self.opponent_secret else 0
        return {
            'action_mask':              self.get_action_mask(),
            'player_secret':            self.player_secret,
            'opponent_secret':          self.opponent_secret,
            'remaining_player':         r1,
            'remaining_opponent':       ropp,
            'self_eliminated_player':   self.self_eliminated[1],
            'self_eliminated_opponent': self.self_eliminated[-1],
            'opp_last_group_size':      getattr(self, 'opp_last_group_size', 0),
            'opp_last_color':           getattr(self, 'opp_last_color', None),
            'opp_played':               getattr(self, 'opp_last_action', None) is not None,
        }

    def get_exploded_colors_summary(self) -> dict:
        """Résumé pour l'interface graphique."""
        return self._make_info()

    # ------------------------------------------------------------------
    # Affichage
    # ------------------------------------------------------------------

    def render(self, mode: str = 'human'):
        color_map = {0: '.', self.white_color: 'W'}
        for c in range(1, self.num_colors + 1):
            color_map[c] = str(c)
        r1   = int(np.sum(self.grid == self.player_secret))
        ropp = int(np.sum(self.grid == self.opponent_secret))
        print(f"Couleur secrète ─ joueur: {self.player_secret}  adversaire: {self.opponent_secret}")
        print(f"Restants        ─ joueur: {r1}  adversaire: {ropp}")
        print(f"Auto-éliminés   ─ joueur: {self.self_eliminated[1]}  adversaire: {self.self_eliminated[-1]}")
        for row in self.grid:
            print(' '.join(color_map.get(int(c), '?') for c in row))
        print()


# ----------------------------------------------------------------------
if __name__ == "__main__":
    env = ColorPop(height=10, width=10, num_colors=5, white_ratio=0.08)
    state = env.reset()
    env.render()
    print(f"state_size déclaré={env.get_state_size()}  réel={state.shape[0]}")

    for step in range(50):
        legal = env.get_legal_actions()
        if not legal:
            print("Plus d'actions possibles.")
            break
        action = int(np.random.choice(legal))
        s, r, done, info = env.step(action)
        print(f"Step {step+1}: action={action}  reward={r:.1f}  "
              f"restants_j={info['remaining_player']}  restants_adv={info['remaining_opponent']}")
        if done:
            print(f"Fin! reward={r}")
            break
    print("ALL_OK")
