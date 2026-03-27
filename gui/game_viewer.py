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
from environments import LineWorld, GridWorld, TicTacToe, ColorPop
from agents import RandomAgent, TabularQLearning, DeepQLearning


# Couleurs
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
GRAY = (128, 128, 128)
RED = (255, 0, 0)
GREEN = (0, 255, 0)
BLUE = (0, 0, 255)
YELLOW = (255, 255, 0)
COLORS = [WHITE, RED, GREEN, BLUE, YELLOW, (255, 128, 0), (128, 0, 255)]


class GameViewer:
    """Visualiseur générique pour les environnements."""
    
    def __init__(self, env, agent=None, fps=2):
        self.env = env
        self.agent = agent
        self.fps = fps
        
        # Initialiser Pygame
        pygame.init()
        self.screen = pygame.display.set_mode((800, 600))
        pygame.display.set_caption("RL Game Viewer")
        self.clock = pygame.time.Clock()
        
        self.running = True
        self.paused = False
        self.state = None

        # Paramètres de layout (utilisés aussi pour les clics en mode humain)
        self.colorpop_cell_size = 50
        self.colorpop_margin = 150
        self.grid_cell_size = 80
        self.grid_margin = 150
        self.ttt_cell_size = 120
        self.ttt_margin = 200
        self.line_cell_size = 60
        self.line_margin = 150

    def _apply_action(self, action: int):
        """Applique une action à l'environnement et met à jour l'état."""
        if self.env.done:
            return

        legal_actions = self.env.get_legal_actions()
        if legal_actions and action not in legal_actions:
            return

        self.state, _, _, _ = self.env.step(action)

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
            x0, y0 = self.colorpop_margin, self.colorpop_margin
            size = self.colorpop_cell_size
            if x0 <= mx < x0 + self.env.width * size and y0 <= my < y0 + self.env.height * size:
                col = (mx - x0) // size
                row = (my - y0) // size
                action = int(row * self.env.width + col)
                self._apply_action(action)

    def _get_end_message(self):
        """Retourne un message de fin de partie selon l'environnement."""
        if not self.env.done:
            return None

        if isinstance(self.env, LineWorld):
            if self.env.position == self.env.goal_pos:
                return "Victoire ! Objectif atteint"
            return "Partie terminée : temps écoulé"

        if isinstance(self.env, GridWorld):
            if self.env.position == self.env.goal_pos:
                return "Victoire ! But atteint"
            return "Partie terminée : échec/timeout"

        if isinstance(self.env, TicTacToe):
            winner = self.env._check_winner()
            if winner == 1:
                return "Victoire !"
            if winner == -1:
                return "Défaite"
            return "Match nul"

        if isinstance(self.env, ColorPop):
            return f"Partie terminée ! Score final: {self.env.score}"

        return "Partie terminée"
        
    def run(self):
        """Boucle principale."""
        self.state = self.env.reset()
        
        while self.running:
            self.handle_events()
            
            if not self.paused and self.agent is not None:
                # L'agent joue automatiquement
                if not self.env.done:
                    legal_actions = self.env.get_legal_actions()
                    if legal_actions:
                        action = self.agent.select_action(self.state, legal_actions)
                        self.state, _, _, _ = self.env.step(action)
                        time.sleep(1.0 / self.fps)
                else:
                    # Redémarrer après une pause
                    time.sleep(2)
                    self.state = self.env.reset()
            
            self.draw()
            self.clock.tick(60)
        
        pygame.quit()
    
    def handle_events(self):
        """Gère les événements clavier/souris."""
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_SPACE:
                    self.paused = not self.paused
                elif event.key == pygame.K_r:
                    self.state = self.env.reset()
                elif event.key == pygame.K_ESCAPE:
                    self.running = False
                elif self.agent is None and not self.paused:
                    self._handle_human_key(event)
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                if self.agent is None and not self.paused:
                    self._handle_human_click(event.pos)
    
    def draw(self):
        """Dessine l'environnement."""
        self.screen.fill(WHITE)
        
        # Dessiner l'environnement (à adapter selon le type)
        if isinstance(self.env, ColorPop):
            self.draw_colorpop()
        elif isinstance(self.env, GridWorld):
            self.draw_gridworld()
        elif isinstance(self.env, TicTacToe):
            self.draw_tictactoe()
        elif isinstance(self.env, LineWorld):
            self.draw_lineworld()
        
        # Instructions
        font = pygame.font.Font(None, 24)
        instructions = [
            "ESPACE: Pause/Play",
            "R: Reset",
            "ESC: Quitter"
        ]

        if self.agent is None:
            if isinstance(self.env, (GridWorld, LineWorld)):
                instructions.append("Mode humain: flèches")
            elif isinstance(self.env, (TicTacToe, ColorPop)):
                instructions.append("Mode humain: clic souris")
        
        y = 10
        for text in instructions:
            surf = font.render(text, True, BLACK)
            self.screen.blit(surf, (10, y))
            y += 25

        # Message de fin de partie
        end_message = self._get_end_message()
        if end_message:
            end_font = pygame.font.Font(None, 40)
            end_surf = end_font.render(end_message, True, RED)
            end_rect = end_surf.get_rect(center=(400, 560))
            self.screen.blit(end_surf, end_rect)
        
        pygame.display.flip()
    
    def draw_colorpop(self):
        """Dessine ColorPop."""
        cell_size = self.colorpop_cell_size
        margin = self.colorpop_margin
        
        for i in range(self.env.height):
            for j in range(self.env.width):
                x = margin + j * cell_size
                y = margin + i * cell_size
                
                color_idx = self.env.grid[i, j]
                color = COLORS[color_idx] if color_idx > 0 else GRAY
                
                pygame.draw.rect(self.screen, color, (x, y, cell_size-2, cell_size-2))
                pygame.draw.rect(self.screen, BLACK, (x, y, cell_size-2, cell_size-2), 1)
        
        # Score
        font = pygame.font.Font(None, 36)
        score_text = font.render(f"Score: {self.env.score}", True, BLACK)
        self.screen.blit(score_text, (margin, margin - 50))
    
    def draw_gridworld(self):
        """Dessine GridWorld."""
        cell_size = self.grid_cell_size
        margin = self.grid_margin
        
        for i in range(self.env.height):
            for j in range(self.env.width):
                x = margin + j * cell_size
                y = margin + i * cell_size
                
                if (i, j) in self.env.obstacles:
                    color = BLACK
                elif (i, j) == self.env.goal_pos:
                    color = GREEN
                elif (i, j) == self.env.position:
                    color = BLUE
                else:
                    color = WHITE
                
                pygame.draw.rect(self.screen, color, (x, y, cell_size-2, cell_size-2))
                pygame.draw.rect(self.screen, GRAY, (x, y, cell_size-2, cell_size-2), 2)
    
    def draw_tictactoe(self):
        """Dessine TicTacToe."""
        cell_size = self.ttt_cell_size
        margin = self.ttt_margin
        
        for i in range(3):
            for j in range(3):
                x = margin + j * cell_size
                y = margin + i * cell_size
                
                pygame.draw.rect(self.screen, WHITE, (x, y, cell_size-2, cell_size-2))
                pygame.draw.rect(self.screen, BLACK, (x, y, cell_size-2, cell_size-2), 2)
                
                value = self.env.board[i, j]
                if value == 1:
                    # Dessiner X
                    pygame.draw.line(self.screen, BLUE, (x+20, y+20), 
                                   (x+cell_size-20, y+cell_size-20), 5)
                    pygame.draw.line(self.screen, BLUE, (x+cell_size-20, y+20), 
                                   (x+20, y+cell_size-20), 5)
                elif value == -1:
                    # Dessiner O
                    pygame.draw.circle(self.screen, RED, 
                                     (x+cell_size//2, y+cell_size//2), 40, 5)
    
    def draw_lineworld(self):
        """Dessine LineWorld."""
        cell_size = self.line_cell_size
        margin = self.line_margin
        
        for i in range(self.env.size):
            x = margin + i * cell_size
            y = 300
            
            if i == self.env.goal_pos:
                color = GREEN
            elif i == self.env.position:
                color = BLUE
            else:
                color = WHITE
            
            pygame.draw.rect(self.screen, color, (x, y, cell_size-2, cell_size-2))
            pygame.draw.rect(self.screen, BLACK, (x, y, cell_size-2, cell_size-2), 2)


def main():
    parser = argparse.ArgumentParser(description='Visualiser un agent en jeu')
    parser.add_argument('--env', type=str, default='colorpop',
                       help='Environnement à visualiser')
    parser.add_argument('--agent', type=str, default='random',
                       help='Agent à utiliser (random, tabular, dqn)')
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
        'colorpop': ColorPop(height=8, width=8, num_colors=4)
    }
    
    env = envs.get(args.env.lower())
    if env is None:
        print(f"Environnement inconnu: {args.env}")
        return
    
    # Créer l'agent
    agent = None
    if args.agent.lower() != 'human':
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
    
    # Lancer le viewer
    viewer = GameViewer(env, agent, fps=args.fps)
    viewer.run()


if __name__ == "__main__":
    main()
