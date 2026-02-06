"""
Utilitaires pour visualiser les résultats d'entraînement.
"""
import matplotlib.pyplot as plt
import numpy as np
from typing import List
import seaborn as sns

sns.set_style("whitegrid")


def plot_training_curves(metrics_list: List[dict], labels: List[str], 
                         title: str = "Courbes d'apprentissage"):
    """
    Affiche les courbes d'apprentissage de plusieurs agents.
    
    Args:
        metrics_list: Liste de dictionnaires de métriques
        labels: Noms des agents
        title: Titre du graphique
    """
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    
    # Récompenses
    for metrics, label in zip(metrics_list, labels):
        rewards = metrics['episode_rewards']
        smoothed = smooth_curve(rewards)
        axes[0].plot(smoothed, label=label, alpha=0.8)
    
    axes[0].set_xlabel('Épisode')
    axes[0].set_ylabel('Récompense')
    axes[0].set_title('Récompenses moyennes')
    axes[0].legend()
    axes[0].grid(True)
    
    # Longueurs d'épisodes
    for metrics, label in zip(metrics_list, labels):
        lengths = metrics['episode_lengths']
        smoothed = smooth_curve(lengths)
        axes[1].plot(smoothed, label=label, alpha=0.8)
    
    axes[1].set_xlabel('Épisode')
    axes[1].set_ylabel('Longueur')
    axes[1].set_title('Longueur moyenne des épisodes')
    axes[1].legend()
    axes[1].grid(True)
    
    plt.tight_layout()
    plt.savefig('training_curves.png', dpi=150)
    plt.show()


def smooth_curve(values: List[float], window: int = 100) -> np.ndarray:
    """Lisse une courbe avec une moyenne mobile."""
    if len(values) < window:
        return np.array(values)
    
    smoothed = np.convolve(values, np.ones(window)/window, mode='valid')
    return smoothed


def plot_comparison_bar(agent_scores: dict, title: str = "Comparaison des agents"):
    """
    Graphique en barres comparant les scores finaux des agents.
    
    Args:
        agent_scores: Dict {agent_name: mean_score}
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    agents = list(agent_scores.keys())
    scores = list(agent_scores.values())
    
    bars = ax.bar(agents, scores, color=sns.color_palette("husl", len(agents)))
    
    ax.set_ylabel('Score moyen')
    ax.set_title(title)
    ax.set_xticklabels(agents, rotation=45, ha='right')
    
    # Ajouter les valeurs sur les barres
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.2f}',
                ha='center', va='bottom')
    
    plt.tight_layout()
    plt.savefig('agent_comparison.png', dpi=150)
    plt.show()


if __name__ == "__main__":
    # Test avec des données fictives
    import json
    
    # Créer des métriques factices
    metrics1 = {
        'episode_rewards': np.random.randn(1000).cumsum() + 50,
        'episode_lengths': np.random.randint(10, 100, 1000)
    }
    
    metrics2 = {
        'episode_rewards': np.random.randn(1000).cumsum() + 70,
        'episode_lengths': np.random.randint(15, 80, 1000)
    }
    
    plot_training_curves(
        [metrics1, metrics2],
        ['Random Agent', 'DQN Agent'],
        'Test Courbes'
    )
    
    plot_comparison_bar({
        'Random': 45.3,
        'DQN': 67.8,
        'REINFORCE': 72.1,
        'PPO': 85.4
    })
