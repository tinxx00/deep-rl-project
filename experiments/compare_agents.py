"""
Script pour comparer plusieurs agents sur un même environnement.
"""
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import numpy as np
from environments import LineWorld, GridWorld, TicTacToe, ColorPop
from agents import RandomAgent, TabularQLearning, DeepQLearning


def compare_agents(env_name: str, num_episodes: int = 1000):
    """Compare tous les agents sur un environnement."""
    
    # Créer l'environnement
    envs = {
        'lineworld': LineWorld(),
        'gridworld': GridWorld(),
        'tictactoe': TicTacToe(),
        'colorpop': ColorPop(height=8, width=8, num_colors=4)
    }
    
    env = envs[env_name.lower()]
    state_size = env.get_state_size()
    action_size = env.get_action_size()
    
    # Créer les agents
    agents = {
        'Random': RandomAgent(action_size),
        'Tabular Q-Learning': TabularQLearning(state_size, action_size),
        'Deep Q-Learning': DeepQLearning(state_size, action_size)
    }
    
    results = {}
    
    for agent_name, agent in agents.items():
        print(f"\n{'='*60}")
        print(f"Entraînement: {agent_name}")
        print(f"{'='*60}")
        
        episode_rewards = []
        
        for episode in range(num_episodes):
            state = env.reset()
            total_reward = 0
            done = False
            
            while not done:
                legal_actions = env.get_legal_actions()
                action = agent.select_action(state, legal_actions)
                
                next_state, reward, done, _ = env.step(action)
                agent.train(state, action, reward, next_state, done)
                
                state = next_state
                total_reward += reward
            
            episode_rewards.append(total_reward)
            
            if (episode + 1) % 100 == 0:
                recent = episode_rewards[-100:]
                print(f"Episode {episode + 1}: Reward = {np.mean(recent):.2f} ± {np.std(recent):.2f}")
        
        # Évaluation finale
        print(f"\n📊 Évaluation finale de {agent_name}...")
        eval_rewards = []
        
        for _ in range(100):
            state = env.reset()
            total_reward = 0
            done = False
            
            while not done:
                legal_actions = env.get_legal_actions()
                action = agent.select_action(state, legal_actions, training=False)
                
                state, reward, done, _ = env.step(action)
                total_reward += reward
            
            eval_rewards.append(total_reward)
        
        results[agent_name] = {
            'train_mean': np.mean(episode_rewards[-100:]),
            'train_std': np.std(episode_rewards[-100:]),
            'eval_mean': np.mean(eval_rewards),
            'eval_std': np.std(eval_rewards)
        }
    
    # Afficher le tableau comparatif
    print(f"\n{'='*80}")
    print(f"RÉSUMÉ COMPARATIF - {env_name.upper()}")
    print(f"{'='*80}")
    print(f"{'Agent':<25} {'Train Score':<20} {'Eval Score':<20}")
    print(f"{'-'*80}")
    
    for agent_name, metrics in results.items():
        train_str = f"{metrics['train_mean']:.2f} ± {metrics['train_std']:.2f}"
        eval_str = f"{metrics['eval_mean']:.2f} ± {metrics['eval_std']:.2f}"
        print(f"{agent_name:<25} {train_str:<20} {eval_str:<20}")
    
    print(f"{'='*80}\n")
    
    # Identifier le meilleur
    best_agent = max(results.items(), key=lambda x: x[1]['eval_mean'])
    print(f"🏆 Meilleur agent: {best_agent[0]} avec un score de {best_agent[1]['eval_mean']:.2f}\n")


def main():
    parser = argparse.ArgumentParser(description='Comparer les agents')
    parser.add_argument('--env', type=str, default='lineworld',
                       help='Environnement (lineworld, gridworld, tictactoe, colorpop)')
    parser.add_argument('--episodes', type=int, default=500,
                       help='Nombre d\'épisodes d\'entraînement')
    
    args = parser.parse_args()
    
    compare_agents(args.env, args.episodes)


if __name__ == "__main__":
    main()
