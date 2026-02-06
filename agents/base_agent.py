"""
Classe de base pour tous les agents.
Définit l'interface commune que tous les agents doivent implémenter.
"""
from abc import ABC, abstractmethod
import numpy as np


class BaseAgent(ABC):
    """Interface de base pour tous les agents."""
    
    def __init__(self, action_size: int):
        self.action_size = action_size
        
    @abstractmethod
    def select_action(self, state: np.ndarray, legal_actions: list) -> int:
        """
        Sélectionne une action étant donné l'état actuel.
        
        Args:
            state: État actuel encodé
            legal_actions: Liste des actions légales
            
        Returns:
            int: Action choisie
        """
        pass
    
    @abstractmethod
    def train(self, state, action, reward, next_state, done):
        """
        Met à jour l'agent avec une transition.
        
        Args:
            state: État actuel
            action: Action prise
            reward: Récompense reçue
            next_state: État suivant
            done: True si épisode terminé
        """
        pass
    
    def save(self, path: str):
        """Sauvegarde le modèle de l'agent."""
        pass
    
    def load(self, path: str):
        """Charge le modèle de l'agent."""
        pass
    
    def reset(self):
        """Réinitialise l'agent pour un nouvel épisode (si nécessaire)."""
        pass
