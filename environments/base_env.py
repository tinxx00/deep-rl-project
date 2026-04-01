"""
Classe de base pour tous les environnements.
Définit l'interface commune que tous les environnements doivent implémenter.
"""
from abc import ABC, abstractmethod
from typing import Tuple, Any
import numpy as np


class BaseEnvironment(ABC):
    """Interface de base pour tous les environnements de jeu."""
    
    def __init__(self):
        self.state = None
        self.done = False
        
    @abstractmethod
    def reset(self) -> np.ndarray:
        """
        Réinitialise l'environnement.
        
        Returns:
            np.ndarray: État initial encodé
        """
        pass
    
    @abstractmethod
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, dict]:
        """
        Exécute une action dans l'environnement.
        
        Args:
            action: Action à exécuter (encodée)
            
        Returns:
            observation: Nouvel état encodé
            reward: Récompense obtenue
            done: True si l'épisode est terminé
            info: Informations supplémentaires
        """
        pass
    
    @abstractmethod
    def get_legal_actions(self) -> list:
        """
        Retourne la liste des actions légales dans l'état courant.
        
        Returns:
            list: Liste des indices d'actions légales
        """
        pass
    
    @abstractmethod
    def get_state_size(self) -> int:
        """Retourne la taille du vecteur d'état."""
        pass
    
    @abstractmethod
    def get_action_size(self) -> int:
        """Retourne le nombre total d'actions possibles."""
        pass

    def get_action_mask(self) -> np.ndarray:
        """
        Masque d'actions autorisées.
        Par défaut: +1 pour action légale, -1 pour action interdite.
        """
        mask = -np.ones(self.get_action_size(), dtype=np.float32)
        legal = self.get_legal_actions()
        if legal:
            mask[legal] = 1.0
        return mask
    
    def render(self, mode='human'):
        """Affiche l'état actuel de l'environnement (optionnel)."""
        pass
    
    def close(self):
        """Nettoie les ressources (optionnel)."""
        pass
