"""
Agent Random: choisit une action aléatoire parmi les actions légales.
Sert de baseline pour comparer les autres algorithmes.
"""
import numpy as np
from .base_agent import BaseAgent


class RandomAgent(BaseAgent):
    """Agent qui choisit des actions aléatoires."""
    
    def __init__(self, action_size: int):
        super().__init__(action_size)
        
    def select_action(self, state: np.ndarray, legal_actions: list, training: bool = True) -> int:
        """
        Choisit une action aléatoire parmi les actions légales.
        
        Args:
            state: État actuel (non utilisé par cet agent)
            legal_actions: Liste des actions légales
            training: Non utilisé pour l'agent random
            
        Returns:
            int: Action choisie aléatoirement
        """
        if not legal_actions:
            # Si aucune action légale, choisir au hasard (ne devrait pas arriver)
            return np.random.randint(0, self.action_size)
        
        return np.random.choice(legal_actions)
    
    def train(self, state, action, reward, next_state, done):
        """
        L'agent random n'apprend pas.
        """
        pass
    
    def __repr__(self):
        return "RandomAgent"


if __name__ == "__main__":
    # Test rapide
    from environments import LineWorld
    
    env = LineWorld()
    agent = RandomAgent(env.get_action_size())
    
    state = env.reset()
    total_reward = 0
    
    for step in range(50):
        legal_actions = env.get_legal_actions()
        action = agent.select_action(state, legal_actions)
        
        next_state, reward, done, _ = env.step(action)
        total_reward += reward
        
        state = next_state
        
        if done:
            print(f"Episode terminé en {step + 1} steps")
            print(f"Récompense totale: {total_reward:.2f}")
            break
