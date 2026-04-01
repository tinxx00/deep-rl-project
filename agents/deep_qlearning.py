"""
Deep Q-Learning (DQN): Q-Learning avec réseau de neurones.
Utilise PyTorch pour approximer la fonction Q avec un réseau profond.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque
import random
from .base_agent import BaseAgent


class QNetwork(nn.Module):
    """Réseau de neurones pour approximer Q(s,a)."""
    
    def __init__(self, state_size: int, action_size: int, hidden_sizes=[128, 128]):
        super(QNetwork, self).__init__()
        
        layers = []
        input_size = state_size
        
        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(input_size, hidden_size))
            layers.append(nn.ReLU())
            input_size = hidden_size
        
        layers.append(nn.Linear(input_size, action_size))
        
        self.network = nn.Sequential(*layers)
    
    def forward(self, state):
        return self.network(state)


class DeepQLearning(BaseAgent):
    """Agent utilisant Deep Q-Learning avec target network et gradient clipping."""
    
    def __init__(self, state_size: int, action_size: int,
                 learning_rate: float = 0.001,
                 discount_factor: float = 0.99,
                 epsilon: float = 1.0,
                 epsilon_min: float = 0.01,
                 epsilon_decay: float = 0.995,
                 batch_size: int = 64,
                 memory_size: int = 50000,
                 hidden_sizes=[256, 256, 128],
                 target_update_freq: int = 200):
        super().__init__(action_size)
        
        self.state_size = state_size
        self.learning_rate = learning_rate
        self.discount_factor = discount_factor
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        self._train_steps = 0   # compteur de mises à jour
        
        # Device
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Réseau Q principal
        self.q_network = QNetwork(state_size, action_size, hidden_sizes).to(self.device)
        # Réseau cible (target network) : copie gelée mise à jour périodiquement
        self.target_network = QNetwork(state_size, action_size, hidden_sizes).to(self.device)
        self.target_network.load_state_dict(self.q_network.state_dict())
        self.target_network.eval()

        self.optimizer = optim.Adam(self.q_network.parameters(), lr=learning_rate)
        self.criterion = nn.MSELoss()
        
        # Mémoire de replay agrandie
        self.memory = deque(maxlen=memory_size)
        
    def select_action(self, state: np.ndarray, legal_actions: list, training: bool = True) -> int:
        """Sélectionne une action avec epsilon-greedy."""
        if not legal_actions:
            return np.random.randint(0, self.action_size)
        
        # Exploration
        if training and np.random.random() < self.epsilon:
            return np.random.choice(legal_actions)
        
        # Exploitation: utiliser le réseau Q
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            q_values = self.q_network(state_tensor).cpu().numpy()[0]
            
            # Choisir la meilleure action légale
            legal_q_values = [(action, q_values[action]) for action in legal_actions]
            best_action = max(legal_q_values, key=lambda x: x[1])[0]
            
        return best_action
    
    def remember(self, state, action, reward, next_state, done):
        """Stocke une transition dans la mémoire."""
        self.memory.append((state, action, reward, next_state, done))
    
    def train(self, state, action, reward, next_state, done):
        """Entraîne le réseau avec une transition."""
        # Stocker dans la mémoire
        self.remember(state, action, reward, next_state, done)
        
        # Entraîner si assez d'expériences
        if len(self.memory) < self.batch_size:
            return
        
        # Échantillonner un batch
        batch = random.sample(self.memory, self.batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        
        # Convertir en tensors
        states = torch.FloatTensor(np.array(states)).to(self.device)
        actions = torch.LongTensor(actions).to(self.device)
        rewards = torch.FloatTensor(rewards).to(self.device)
        next_states = torch.FloatTensor(np.array(next_states)).to(self.device)
        dones = torch.FloatTensor(dones).to(self.device)
        
        # Q-values actuelles
        current_q_values = self.q_network(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        
        # Q-values cibles via le target network (plus stable)
        with torch.no_grad():
            next_q_values = self.target_network(next_states).max(1)[0]
            target_q_values = rewards + (1 - dones) * self.discount_factor * next_q_values
        
        # Loss et backpropagation avec gradient clipping
        loss = self.criterion(current_q_values, target_q_values)
        
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), max_norm=1.0)
        self.optimizer.step()
        
        # Mise à jour périodique du target network
        self._train_steps += 1
        if self._train_steps % self.target_update_freq == 0:
            self.target_network.load_state_dict(self.q_network.state_dict())
        
        # Décroissance epsilon
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
    
    def save(self, path: str):
        """Sauvegarde le modèle."""
        torch.save({
            'q_network_state_dict': self.q_network.state_dict(),
            'target_network_state_dict': self.target_network.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
            'train_steps': self._train_steps,
        }, path)
        print(f"Modèle sauvegardé: {path}")
    
    def load(self, path: str):
        """Charge le modèle."""
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.q_network.load_state_dict(checkpoint['q_network_state_dict'])
        if 'target_network_state_dict' in checkpoint:
            self.target_network.load_state_dict(checkpoint['target_network_state_dict'])
        else:
            self.target_network.load_state_dict(self.q_network.state_dict())
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.epsilon = checkpoint['epsilon']
        self._train_steps = checkpoint.get('train_steps', 0)
        print(f"Modèle chargé: {path}")
    
    def __repr__(self):
        return f"DeepQLearning(memory={len(self.memory)}, ε={self.epsilon:.3f})"


if __name__ == "__main__":
    # Test rapide
    from environments import GridWorld
    
    env = GridWorld()
    agent = DeepQLearning(
        state_size=env.get_state_size(),
        action_size=env.get_action_size(),
        hidden_sizes=[64, 64]
    )
    
    print(f"Device: {agent.device}")
    print(f"Network: {agent.q_network}\n")
    
    # Entraînement rapide
    for episode in range(100):
        state = env.reset()
        total_reward = 0
        
        for step in range(100):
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
