"""
Script pour visualiser l'apprentissage d'un agent en temps réel.
Affiche les courbes de progression pour voir si l'agent apprend.
"""
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import matplotlib
matplotlib.use('Agg')  # Backend non-interactif
import matplotlib.pyplot as plt
from environments import LineWorld, GridWorld, TicTacToe, ColorPop
from agents import RandomAgent, TabularQLearning, DeepQLearning


def visualize_learning(env_name='lineworld', agent_type='tabular', episodes=500):
    """
    Visualise l'apprentissage avec des graphiques.
    """
    print(f"\n{'='*70}")
    print(f"ANALYSE D'APPRENTISSAGE: {agent_type.upper()} sur {env_name.upper()}")
    print(f"{'='*70}\n")
    
    # Créer environnement
    envs = {
        'lineworld': LineWorld(),
        'gridworld': GridWorld(),
        'tictactoe': TicTacToe(),
        'colorpop': ColorPop(height=8, width=8, num_colors=4)
    }
    env = envs[env_name.lower()]
    
    state_size = env.get_state_size()
    action_size = env.get_action_size()
    
    # Créer agent
    if agent_type.lower() == 'random':
        agent = RandomAgent(action_size)
    elif agent_type.lower() == 'tabular':
        agent = TabularQLearning(state_size, action_size)
    elif agent_type.lower() == 'dqn':
        agent = DeepQLearning(state_size, action_size)
    else:
        raise ValueError(f"Agent inconnu: {agent_type}")
    
    # Métriques à tracker
    episode_rewards = []
    episode_lengths = []
    epsilon_values = []
    smoothed_rewards = []
    
    print(f"🎯 Entraînement de {episodes} épisodes...\n")
    
    for episode in range(episodes):
        state = env.reset()
        total_reward = 0
        steps = 0
        done = False
        
        while not done:
            legal_actions = env.get_legal_actions()
            action = agent.select_action(state, legal_actions)
            
            next_state, reward, done, _ = env.step(action)
            agent.train(state, action, reward, next_state, done)
            
            state = next_state
            total_reward += reward
            steps += 1
        
        episode_rewards.append(total_reward)
        episode_lengths.append(steps)
        
        # Epsilon pour DQN/Tabular
        if hasattr(agent, 'epsilon'):
            epsilon_values.append(agent.epsilon)
        
        # Moyenne glissante (smoothing)
        window = min(50, len(episode_rewards))
        if len(episode_rewards) >= window:
            smoothed = np.mean(episode_rewards[-window:])
            smoothed_rewards.append(smoothed)
        
        # Affichage progression
        if (episode + 1) % 100 == 0:
            recent = episode_rewards[-100:]
            print(f"Episode {episode + 1}/{episodes} - "
                  f"Reward: {np.mean(recent):.2f} ± {np.std(recent):.2f}, "
                  f"Steps: {np.mean(episode_lengths[-100:]):.1f}")
    
    # Analyse des résultats
    print(f"\n{'='*70}")
    print("ANALYSE DES RÉSULTATS")
    print(f"{'='*70}\n")
    
    # 1. Tendance générale
    first_100 = np.mean(episode_rewards[:100])
    last_100 = np.mean(episode_rewards[-100:])
    improvement = ((last_100 - first_100) / abs(first_100) * 100) if first_100!= 0 else 0
    
    print(f"📊 Récompenses:")
    print(f"   Premiers 100 épisodes: {first_100:.2f}")
    print(f"   Derniers 100 épisodes: {last_100:.2f}")
    print(f"   Amélioration: {improvement:+.1f}%")
    
    if improvement > 10:
        print(f"   ✅ L'AGENT APPREND BIEN! (+{improvement:.1f}%)")
    elif improvement > 0:
        print(f"   ⚠️  L'agent apprend un peu (+{improvement:.1f}%)")
    else:
        print(f"   ❌ L'agent n'apprend pas ou régresse ({improvement:.1f}%)")
    
    # 2. Stabilité
    std_last = np.std(episode_rewards[-100:])
    print(f"\n📈 Stabilité:")
    print(f"   Écart-type (100 derniers): {std_last:.2f}")
    if std_last < np.std(episode_rewards[:100]):
        print(f"   ✅ Les performances se stabilisent")
    else:
        print(f"   ⚠️  Performances encore variables")
    
    # 3. Longueur des épisodes
    if len(episode_lengths) > 100:
        first_lengths = np.mean(episode_lengths[:100])
        last_lengths = np.mean(episode_lengths[-100:])
        print(f"\n⏱️  Efficacité:")
        print(f"   Longueur moyenne début: {first_lengths:.1f} steps")
        print(f"   Longueur moyenne fin: {last_lengths:.1f} steps")
        if last_lengths < first_lengths:
            print(f"   ✅ L'agent atteint le goal plus rapidement!")
        
    # 4. Epsilon (exploration vs exploitation)
    if epsilon_values:
        print(f"\n🎲 Exploration:")
        print(f"   Epsilon début: {epsilon_values[0]:.3f}")
        print(f"   Epsilon fin: {epsilon_values[-1]:.3f}")
        print(f"   ✅ Bonne décroissance de l'exploration")
    
    # Créer graphiques
    print(f"\n📊 Génération des graphiques...")
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f'Analyse d\'apprentissage: {agent_type.upper()} sur {env_name.upper()}', fontsize=16)
    
    # 1. Récompenses brutes
    axes[0, 0].plot(episode_rewards, alpha=0.3, color='blue', label='Récompense brute')
    if smoothed_rewards:
        axes[0, 0].plot(range(len(smoothed_rewards)), smoothed_rewards, 
                       color='red', linewidth=2, label='Moyenne glissante (50)')
    axes[0, 0].set_xlabel('Épisode')
    axes[0, 0].set_ylabel('Récompense')
    axes[0, 0].set_title('Évolution des récompenses')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. Longueur des épisodes
    axes[0, 1].plot(episode_lengths, alpha=0.5, color='green')
    if len(episode_lengths) > 50:
        smoothed_lengths = np.convolve(episode_lengths, np.ones(50)/50, mode='valid')
        axes[0, 1].plot(range(len(smoothed_lengths)), smoothed_lengths, 
                       color='darkgreen', linewidth=2, label='Moyenne glissante')
    axes[0, 1].set_xlabel('Épisode')
    axes[0, 1].set_ylabel('Nombre de steps')
    axes[0, 1].set_title('Longueur des épisodes')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. Epsilon (si applicable)
    if epsilon_values:
        axes[1, 0].plot(epsilon_values, color='orange', linewidth=2)
        axes[1, 0].set_xlabel('Épisode')
        axes[1, 0].set_ylabel('Epsilon (ε)')
        axes[1, 0].set_title('Décroissance de l\'exploration')
        axes[1, 0].grid(True, alpha=0.3)
    else:
        axes[1, 0].text(0.5, 0.5, 'Epsilon non applicable\n(Agent Random)', 
                       ha='center', va='center', fontsize=12)
        axes[1, 0].axis('off')
    
    # 4. Distribution des récompenses (avant/après)
    first_half = episode_rewards[:len(episode_rewards)//2]
    second_half = episode_rewards[len(episode_rewards)//2:]
    
    axes[1, 1].hist(first_half, bins=20, alpha=0.5, color='red', label='1ère moitié')
    axes[1, 1].hist(second_half, bins=20, alpha=0.5, color='green', label='2ème moitié')
    axes[1, 1].set_xlabel('Récompense')
    axes[1, 1].set_ylabel('Fréquence')
    axes[1, 1].set_title('Distribution des récompenses')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    filename = f'learning_analysis_{env_name}_{agent_type}.png'
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    print(f"✅ Graphiques sauvegardés: {filename}")
    
    print(f"\n{'='*70}\n")
    
    return {
        'improvement': improvement,
        'final_reward': last_100,
        'final_std': std_last
    }


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Analyser l\'apprentissage d\'un agent')
    parser.add_argument('--env', type=str, default='lineworld',
                       help='Environnement (lineworld, gridworld, tictactoe, colorpop)')
    parser.add_argument('--agent', type=str, default='tabular',
                       help='Agent (random, tabular, dqn)')
    parser.add_argument('--episodes', type=int, default=500,
                       help='Nombre d\'épisodes')
    
    args = parser.parse_args()
    
    results = visualize_learning(args.env, args.agent, args.episodes)
