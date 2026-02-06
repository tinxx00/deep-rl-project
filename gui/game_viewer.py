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
        
    def run(self):
        """Boucle principale."""
        state = self.env.reset()
        
        while self.running:
            self.handle_events()
            
            if not self.paused and self.agent is not None:
                # L'agent joue automatiquement
                if not self.env.done:
                    legal_actions = self.env.get_legal_actions()
                    if legal_actions:
                        action = self.agent.select_action(state, legal_actions)
                        state, reward, done, _ = self.env.step(action)
                        time.sleep(1.0 / self.fps)
                else:
                    # Redémarrer après une pause
                    time.sleep(2)
                    state = self.env.reset()
            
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
                    self.env.reset()
                elif event.key == pygame.K_ESCAPE:
                    self.running = False
    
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
        
        y = 10
        for text in instructions:
            surf = font.render(text, True, BLACK)
            self.screen.blit(surf, (10, y))
            y += 25
        
        pygame.display.flip()
    
    def draw_colorpop(self):
        """Dessine ColorPop."""
        cell_size = 50
        margin = 150
        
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
        cell_size = 80
        margin = 150
        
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
        cell_size = 120
        margin = 200
        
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
        cell_size = 60
        margin = 150
        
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
