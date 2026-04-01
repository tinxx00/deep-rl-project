"""
LineWorld: Environnement 1D simple pour tester les algorithmes.

Le but est d'atteindre la position cible depuis une position de départ.
État: position sur une ligne de N cases
Actions: gauche (0) ou droite (1)
Récompense: +1 si atteint la cible, -1 si atteint la case de défaite
"""
import numpy as np
from .base_env import BaseEnvironment


class LineWorld(BaseEnvironment):
    """Environnement 1D linéaire."""
    
    def __init__(self, size=5, start_pos=2, goal_pos=4, lose_pos=0, max_steps=20):
        super().__init__()
        self.size = size
        self.start_pos = start_pos
        self.goal_pos = goal_pos
        self.lose_pos = lose_pos
        self.max_steps = max_steps
        
        self.position = None
        self.steps = 0
        
    def reset(self) -> np.ndarray:
        """Réinitialise la position au début."""
        self.position = self.start_pos
        self.steps = 0
        self.done = False
        return self._get_state()
    
    def step(self, action: int):
        """
        Actions: 0=gauche, 1=droite
        """
        if self.done:
            raise RuntimeError("Episode terminé. Appelez reset().")
        
        # Exécuter l'action
        if action == 0:  # Gauche
            self.position = max(0, self.position - 1)
        elif action == 1:  # Droite
            self.position = min(self.size - 1, self.position + 1)
        
        self.steps += 1
        
        # Calculer la récompense
        if self.position == self.goal_pos:
            reward = 1.0
            self.done = True
        elif self.position == self.lose_pos:
            reward = -1.0
            self.done = True
        else:
            reward = 0.0
            
        # Timeout
        if self.steps >= self.max_steps:
            self.done = True
            if reward == 0.0:
                reward = -1.0
            
        return self._get_state(), reward, self.done, {}
    
    def _get_state(self) -> np.ndarray:
        """Encode l'état comme un one-hot vector."""
        state = np.zeros(self.size, dtype=np.float32)
        state[self.position] = 1.0
        return state
    
    def get_legal_actions(self) -> list:
        """Toutes les actions sont toujours légales."""
        return [0, 1]
    
    def get_state_size(self) -> int:
        return self.size
    
    def get_action_size(self) -> int:
        return 2
    
    def render(self, mode='human'):
        """Affiche l'environnement en mode texte."""
        line = ['-'] * self.size
        line[self.position] = 'A'  # Agent
        line[self.goal_pos] = 'G' if self.position != self.goal_pos else 'X'  # Goal
        if self.position != self.lose_pos:
            line[self.lose_pos] = 'L'
        print(''.join(line))


if __name__ == "__main__":
    # Test rapide
    env = LineWorld()
    state = env.reset()
    env.render()
    
    for _ in range(20):
        action = np.random.choice([0, 1])
        state, reward, done, _ = env.step(action)
        env.render()
        print(f"Action: {'←' if action == 0 else '→'}, Reward: {reward:.2f}")
        if done:
            print("Terminé!")
            break
