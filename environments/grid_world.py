"""
GridWorld: Environnement 2D avec obstacles.

Le but est d'atteindre la case cible en évitant les obstacles.
État: position (x, y) sur une grille
Actions: haut (0), droite (1), bas (2), gauche (3)
Récompense: +1 si atteint la cible, -1 si obstacle, -0.01 par step sinon
"""
import numpy as np
from .base_env import BaseEnvironment


class GridWorld(BaseEnvironment):
    """Environnement grille 2D avec obstacles."""
    
    def __init__(self, height=5, width=5, obstacles=None, max_steps=100):
        super().__init__()
        self.height = height
        self.width = width
        self.max_steps = max_steps
        
        # Obstacles par défaut
        if obstacles is None:
            obstacles = [(1, 1), (1, 2), (2, 1), (3, 3)]
        self.obstacles = set(obstacles)
        
        # Positions de départ et d'arrivée
        self.start_pos = (0, 0)
        self.goal_pos = (height - 1, width - 1)
        
        self.position = None
        self.steps = 0
        
    def reset(self) -> np.ndarray:
        """Réinitialise la position."""
        self.position = self.start_pos
        self.steps = 0
        self.done = False
        return self._get_state()
    
    def step(self, action: int):
        """
        Actions: 0=haut, 1=droite, 2=bas, 3=gauche
        """
        if self.done:
            raise RuntimeError("Episode terminé. Appelez reset().")
        
        y, x = self.position
        
        # Exécuter l'action
        if action == 0:  # Haut
            y = max(0, y - 1)
        elif action == 1:  # Droite
            x = min(self.width - 1, x + 1)
        elif action == 2:  # Bas
            y = min(self.height - 1, y + 1)
        elif action == 3:  # Gauche
            x = max(0, x - 1)
        
        new_pos = (y, x)
        self.steps += 1
        
        # Calculer la récompense
        if new_pos in self.obstacles:
            reward = -1.0
            # Reste à la position actuelle
        elif new_pos == self.goal_pos:
            reward = 1.0
            self.position = new_pos
            self.done = True
        else:
            reward = -0.01
            self.position = new_pos
        
        # Timeout
        if self.steps >= self.max_steps:
            self.done = True
            
        return self._get_state(), reward, self.done, {}
    
    def _get_state(self) -> np.ndarray:
        """Encode l'état comme un vecteur aplati de la grille."""
        state = np.zeros((self.height, self.width), dtype=np.float32)
        state[self.position] = 1.0  # Position de l'agent
        return state.flatten()
    
    def get_legal_actions(self) -> list:
        """Toutes les actions sont toujours légales."""
        return [0, 1, 2, 3]
    
    def get_state_size(self) -> int:
        return self.height * self.width
    
    def get_action_size(self) -> int:
        return 4
    
    def render(self, mode='human'):
        """Affiche la grille."""
        grid = [['.' for _ in range(self.width)] for _ in range(self.height)]
        
        # Obstacles
        for y, x in self.obstacles:
            grid[y][x] = '#'
        
        # Goal
        gy, gx = self.goal_pos
        grid[gy][gx] = 'G'
        
        # Agent
        ay, ax = self.position
        grid[ay][ax] = 'A' if (ay, ax) != self.goal_pos else 'X'
        
        for row in grid:
            print(' '.join(row))
        print()


if __name__ == "__main__":
    # Test rapide
    env = GridWorld()
    state = env.reset()
    env.render()
    
    actions_map = ['↑', '→', '↓', '←']
    for _ in range(30):
        action = np.random.choice([0, 1, 2, 3])
        state, reward, done, _ = env.step(action)
        env.render()
        print(f"Action: {actions_map[action]}, Reward: {reward:.2f}")
        if done:
            print("Terminé!")
            break
