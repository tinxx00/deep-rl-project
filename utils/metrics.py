"""
Utilitaire pour tracker et sauvegarder les métriques d'entraînement.
"""
import numpy as np
import time
from typing import Dict, List
import json


class MetricsTracker:
    """Classe pour tracker les métriques pendant l'entraînement."""
    
    def __init__(self):
        self.reset()
        
    def reset(self):
        """Réinitialise toutes les métriques."""
        self.episode_rewards = []
        self.episode_lengths = []
        self.episode_times = []
        self.training_start_time = None
        
    def start_episode(self):
        """Démarre le chrono pour un épisode."""
        self.episode_start_time = time.time()
        
    def end_episode(self, total_reward: float, episode_length: int):
        """Enregistre les métriques d'un épisode."""
        episode_time = time.time() - self.episode_start_time
        
        self.episode_rewards.append(total_reward)
        self.episode_lengths.append(episode_length)
        self.episode_times.append(episode_time)
        
    def get_stats(self, last_n: int = 100) -> Dict:
        """
        Calcule les statistiques sur les derniers épisodes.
        
        Args:
            last_n: Nombre d'épisodes à considérer
            
        Returns:
            Dict avec les statistiques
        """
        if len(self.episode_rewards) == 0:
            return {}
        
        recent_rewards = self.episode_rewards[-last_n:]
        recent_lengths = self.episode_lengths[-last_n:]
        recent_times = self.episode_times[-last_n:]
        
        return {
            'mean_reward': np.mean(recent_rewards),
            'std_reward': np.std(recent_rewards),
            'mean_length': np.mean(recent_lengths),
            'std_length': np.std(recent_lengths),
            'mean_time_per_episode': np.mean(recent_times),
            'total_episodes': len(self.episode_rewards)
        }
    
    def save(self, filepath: str):
        """Sauvegarde les métriques dans un fichier JSON."""
        data = {
            'episode_rewards': self.episode_rewards,
            'episode_lengths': self.episode_lengths,
            'episode_times': self.episode_times
        }
        
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)
        
        print(f"Métriques sauvegardées dans {filepath}")
    
    def load(self, filepath: str):
        """Charge les métriques depuis un fichier JSON."""
        with open(filepath, 'r') as f:
            data = json.load(f)
        
        self.episode_rewards = data['episode_rewards']
        self.episode_lengths = data['episode_lengths']
        self.episode_times = data['episode_times']
        
        print(f"Métriques chargées depuis {filepath}")
    
    def print_summary(self, last_n: int = 100):
        """Affiche un résumé des métriques."""
        stats = self.get_stats(last_n)
        
        if not stats:
            print("Aucune métrique disponible")
            return
        
        print(f"\n{'='*50}")
        print(f"Statistiques sur les {min(last_n, stats['total_episodes'])} derniers épisodes:")
        print(f"{'='*50}")
        print(f"Récompense moyenne: {stats['mean_reward']:.2f} ± {stats['std_reward']:.2f}")
        print(f"Longueur moyenne:   {stats['mean_length']:.1f} ± {stats['std_length']:.1f}")
        print(f"Temps par épisode:  {stats['mean_time_per_episode']:.3f}s")
        print(f"Total épisodes:     {stats['total_episodes']}")
        print(f"{'='*50}\n")


if __name__ == "__main__":
    # Test
    tracker = MetricsTracker()
    
    for i in range(10):
        tracker.start_episode()
        time.sleep(0.01)  # Simule un épisode
        tracker.end_episode(
            total_reward=np.random.randn() * 10 + 50,
            episode_length=np.random.randint(10, 100)
        )
    
    tracker.print_summary()
    tracker.save('test_metrics.json')
