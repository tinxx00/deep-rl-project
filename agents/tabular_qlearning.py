"""
Tabular Q-Learning: Apprentissage par renforcement avec table Q.
Fonctionne bien pour les environnements avec un espace d'états discret et petit.
"""
import numpy as np
import pickle
from .base_agent import BaseAgent


class TabularQLearning(BaseAgent):
    """Agent utilisant Q-Learning tabulaire."""
    
    def __init__(self, state_size: int, action_size: int, 
                 learning_rate: float = 0.1,
                 discount_factor: float = 0.99,
                 epsilon: float = 1.0,
                 epsilon_min: float = 0.01,
                 epsilon_decay: float = 0.995):
        super().__init__(action_size)
        
        self.state_size = state_size
        self.learning_rate = learning_rate
        self.discount_factor = discount_factor
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        
        # Table Q: dictionnaire {state_hash: [Q-values pour chaque action]}
        self.q_table = {}
        
    def _state_to_key(self, state: np.ndarray) -> str:
        """Convertit un état en clé hashable pour la table Q."""
        return str(state.tobytes())
    
    def _get_q_values(self, state: np.ndarray) -> np.ndarray:
        """Récupère les Q-values pour un état (initialise à 0 si nouveau)."""
        key = self._state_to_key(state)
        if key not in self.q_table:
            self.q_table[key] = np.zeros(self.action_size)
        return self.q_table[key]
    
    def select_action(self, state: np.ndarray, legal_actions: list, training: bool = True) -> int:
        """
        Sélectionne une action avec epsilon-greedy.
        
        Args:
            state: État actuel
            legal_actions: Actions légales
            training: Si True, utilise epsilon-greedy, sinon greedy pur
        """
        if not legal_actions:
            return np.random.randint(0, self.action_size)
        
        # Exploration vs Exploitation
        if training and np.random.random() < self.epsilon:
            return np.random.choice(legal_actions)
        
        # Greedy: choisir la meilleure action parmi les légales
        q_values = self._get_q_values(state)
        legal_q_values = [(action, q_values[action]) for action in legal_actions]
        best_action = max(legal_q_values, key=lambda x: x[1])[0]
        
        return best_action
    
    def train(self, state, action, reward, next_state, done):
        """
        Met à jour la table Q avec la règle de Q-Learning.
        Q(s,a) = Q(s,a) + α * [r + γ * max Q(s',a') - Q(s,a)]
        """
        current_q = self._get_q_values(state)[action]
        
        if done:
            target_q = reward
        else:
            next_q_values = self._get_q_values(next_state)
            target_q = reward + self.discount_factor * np.max(next_q_values)
        
        # Mise à jour
        key = self._state_to_key(state)
        self.q_table[key][action] += self.learning_rate * (target_q - current_q)
        
        # Décroissance epsilon
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
    
    def save(self, path: str):
        """Sauvegarde la table Q."""
        with open(path, 'wb') as f:
            pickle.dump({
                'q_table': self.q_table,
                'epsilon': self.epsilon,
                'action_size': self.action_size,
                'state_size': self.state_size
            }, f)
        print(f"Modèle sauvegardé: {path}")
    
    def load(self, path: str):
        """Charge la table Q."""
        with open(path, 'rb') as f:
            data = pickle.load(f)
            self.q_table = data['q_table']
            self.epsilon = data['epsilon']
        print(f"Modèle chargé: {path}")
    
    def __repr__(self):
        return f"TabularQLearning(states={len(self.q_table)}, ε={self.epsilon:.3f})"


if __name__ == "__main__":
    # Test rapide
    from environments import LineWorld
    
    env = LineWorld(size=10)
    agent = TabularQLearning(
        state_size=env.get_state_size(),
        action_size=env.get_action_size()
    )
    
    # Entraînement rapide
    for episode in range(100):
        state = env.reset()
        total_reward = 0
        
        for step in range(50):
            legal_actions = env.get_legal_actions()
            action = agent.select_action(state, legal_actions)
            
            next_state, reward, done, _ = env.step(action)
            agent.train(state, action, reward, next_state, done)
            
            state = next_state
            total_reward += reward
            
            if done:
                break
        
        if (episode + 1) % 20 == 0:
            print(f"Episode {episode + 1}: Reward = {total_reward:.2f}, ε = {agent.epsilon:.3f}")
    
    print(f"\n{agent}")
    print(f"États explorés: {len(agent.q_table)}")
