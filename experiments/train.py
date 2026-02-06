"""
Script principal pour entraîner les agents sur les différents environnements.
"""
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import time
import numpy as np
from typing import Dict

from environments import LineWorld, GridWorld, TicTacToe, ColorPop
from agents import RandomAgent, TabularQLearning, DeepQLearning
from utils import MetricsTracker


def get_environment(env_name: str):
    """Retourne l'environnement demandé."""
    envs = {
        'lineworld': LineWorld,
        'gridworld': GridWorld,
        'tictactoe': TicTacToe,
        'colorpop': ColorPop
    }
    
    if env_name.lower() not in envs:
        raise ValueError(f"Environnement inconnu: {env_name}")
    
    return envs[env_name.lower()]()


def get_agent(agent_name: str, env):
    """Retourne l'agent demandé."""
    state_size = env.get_state_size()
    action_size = env.get_action_size()
    
    agents = {
        'random': lambda: RandomAgent(action_size),
        'tabular': lambda: TabularQLearning(state_size, action_size),
        'dqn': lambda: DeepQLearning(state_size, action_size)
    }
    
    if agent_name.lower() not in agents:
        raise ValueError(f"Agent inconnu: {agent_name}. Disponibles: {list(agents.keys())}")
    
    return agents[agent_name.lower()]()


def train(env, agent, num_episodes: int = 1000, verbose: bool = True) -> MetricsTracker:
    """
    Entraîne un agent sur un environnement.
    
    Args:
        env: Environnement
        agent: Agent à entraîner
        num_episodes: Nombre d'épisodes
        verbose: Afficher les progrès
        
    Returns:
        MetricsTracker avec les résultats
    """
    tracker = MetricsTracker()
    
    for episode in range(num_episodes):
        tracker.start_episode()
        
        state = env.reset()
        done = False
        total_reward = 0
        episode_length = 0
        
        while not done:
            legal_actions = env.get_legal_actions()
            action = agent.select_action(state, legal_actions)
            
            next_state, reward, done, info = env.step(action)
            
            # Entraîner l'agent (pour les agents qui apprennent)
            agent.train(state, action, reward, next_state, done)
            
            state = next_state
            total_reward += reward
            episode_length += 1
        
        tracker.end_episode(total_reward, episode_length)
        
        # Affichage périodique
        if verbose and (episode + 1) % 100 == 0:
            stats = tracker.get_stats(last_n=100)
            print(f"Episode {episode + 1}/{num_episodes} - "
                  f"Reward: {stats['mean_reward']:.2f} ± {stats['std_reward']:.2f}, "
                  f"Length: {stats['mean_length']:.1f}")
    
    return tracker


def evaluate(env, agent, num_episodes: int = 100) -> Dict:
    """
    Évalue un agent entraîné (mode greedy, sans exploration).
    
    Returns:
        Dict avec les métriques d'évaluation
    """
    rewards = []
    lengths = []
    times = []
    
    for _ in range(num_episodes):
        state = env.reset()
        done = False
        total_reward = 0
        episode_length = 0
        
        start_time = time.time()
        
        while not done:
            legal_actions = env.get_legal_actions()
            action = agent.select_action(state, legal_actions, training=False)
            
            next_state, reward, done, _ = env.step(action)
            
            state = next_state
            total_reward += reward
            episode_length += 1
        
        episode_time = time.time() - start_time
        
        rewards.append(total_reward)
        lengths.append(episode_length)
        times.append(episode_time)
    
    return {
        'mean_reward': np.mean(rewards),
        'std_reward': np.std(rewards),
        'mean_length': np.mean(lengths),
        'mean_time_per_move': np.mean(times) / np.mean(lengths)
    }


def main():
    parser = argparse.ArgumentParser(description='Entraîner un agent RL')
    parser.add_argument('--env', type=str, default='lineworld',
                       help='Environnement (lineworld, gridworld, tictactoe, colorpop)')
    parser.add_argument('--agent', type=str, default='random',
                       help='Agent (random, tabular, dqn)')
    parser.add_argument('--episodes', type=int, default=1000,
                       help='Nombre d\'épisodes d\'entraînement')
    parser.add_argument('--eval-episodes', type=int, default=100,
                       help='Nombre d\'épisodes d\'évaluation')
    parser.add_argument('--save', type=str, default=None,
                       help='Chemin pour sauvegarder les métriques')
    
    args = parser.parse_args()
    
    print(f"\n{'='*60}")
    print(f"Entraînement: {args.agent.upper()} sur {args.env.upper()}")
    print(f"{'='*60}\n")
    
    # Créer l'environnement et l'agent
    env = get_environment(args.env)
    agent = get_agent(args.agent, env)
    
    # Entraînement
    print("🎯 Entraînement...")
    tracker = train(env, agent, num_episodes=args.episodes)
    tracker.print_summary()
    
    # Évaluation
    print("\n📊 Évaluation...")
    eval_stats = evaluate(env, agent, num_episodes=args.eval_episodes)
    print(f"Score moyen: {eval_stats['mean_reward']:.2f} ± {eval_stats['std_reward']:.2f}")
    print(f"Longueur moyenne: {eval_stats['mean_length']:.1f}")
    print(f"Temps par coup: {eval_stats['mean_time_per_move']:.4f}s")
    
    # Sauvegarde
    if args.save:
        tracker.save(args.save)
        # Sauvegarder aussi le modèle de l'agent
        model_path = args.save.replace('.json', '_model.pkl')
        try:
            agent.save(model_path)
        except:
            pass
    
    print("\n✅ Terminé!\n")


if __name__ == "__main__":
    main()
