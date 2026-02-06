"""
Script pour comparer visuellement Random vs DQN entraîné sur ColorPop
"""
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from environments import ColorPop
from agents import RandomAgent, DeepQLearning

def demo_comparison():
    """Démo comparative entre Random et DQN"""
    
    print("\n" + "="*70)
    print("COMPARAISON: Random vs DQN entraîné sur ColorPop")
    print("="*70 + "\n")
    
    env = ColorPop(height=8, width=8, num_colors=4)
    
    # Test Random
    print("🎲 Agent Random (baseline)...")
    random_agent = RandomAgent(env.get_action_size())
    random_scores = []
    
    for i in range(50):
        state = env.reset()
        done = False
        
        while not done:
            legal_actions = env.get_legal_actions()
            action = random_agent.select_action(state, legal_actions, training=False)
            state, reward, done, _ = env.step(action)
        
        random_scores.append(env.score)
    
    random_mean = sum(random_scores) / len(random_scores)
    print(f"   Score moyen: {random_mean:.2f}")
    
    # Test DQN
    print("\n🧠 Agent DQN (entraînement rapide)...")
    dqn_agent = DeepQLearning(
        state_size=env.get_state_size(),
        action_size=env.get_action_size(),
        hidden_sizes=[128, 128]
    )
    
    # Entraînement rapide
    print("   Entraînement en cours...")
    for episode in range(500):
        state = env.reset()
        done = False
        
        while not done:
            legal_actions = env.get_legal_actions()
            action = dqn_agent.select_action(state, legal_actions)
            next_state, reward, done, _ = env.step(action)
            dqn_agent.train(state, action, reward, next_state, done)
            state = next_state
        
        if (episode + 1) % 100 == 0:
            print(f"      Episode {episode + 1}/500")
    
    # Évaluation DQN
    dqn_agent.epsilon = 0.0  # Mode exploitation pur
    dqn_scores = []
    
    for i in range(50):
        state = env.reset()
        done = False
        
        while not done:
            legal_actions = env.get_legal_actions()
            action = dqn_agent.select_action(state, legal_actions, training=False)
            state, reward, done, _ = env.step(action)
        
        dqn_scores.append(env.score)
    
    dqn_mean = sum(dqn_scores) / len(dqn_scores)
    print(f"   Score moyen: {dqn_mean:.2f}")
    
    # Résumé
    print("\n" + "="*70)
    print("RÉSULTATS")
    print("="*70)
    print(f"Random:  {random_mean:.2f} points")
    print(f"DQN:     {dqn_mean:.2f} points")
    
    improvement = ((dqn_mean - random_mean) / random_mean * 100) if random_mean > 0 else 0
    if improvement > 0:
        print(f"\n🏆 DQN est {improvement:.1f}% meilleur que Random!")
    else:
        print(f"\n⚠️  DQN a besoin de plus d'entraînement")
    print("="*70 + "\n")

if __name__ == "__main__":
    demo_comparison()
