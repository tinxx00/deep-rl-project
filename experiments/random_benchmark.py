"""
Benchmark de simulation avec joueur random.
Calcule le nombre de parties par seconde pour chaque environnement.
"""
import time
import argparse
import os
import sys

# Permet l'exécution via:
# - python -m experiments.random_benchmark
# - python experiments/random_benchmark.py
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from environments import LineWorld, GridWorld, TicTacToe, ColorPop
from agents import RandomAgent


def benchmark_env(env_ctor, episodes: int):
    env = env_ctor()
    agent = RandomAgent(env.get_action_size())

    t0 = time.perf_counter()
    for _ in range(episodes):
        state = env.reset()
        done = False

        while not done:
            legal_actions = env.get_legal_actions()
            action = agent.select_action(state, legal_actions, training=False)
            state, _, done, _ = env.step(action)

    elapsed = time.perf_counter() - t0
    games_per_second = episodes / elapsed if elapsed > 0 else float("inf")
    return elapsed, games_per_second


def main():
    parser = argparse.ArgumentParser(description="Benchmark random: parties/seconde")
    parser.add_argument("--episodes", type=int, default=1000,
                        help="Nombre de parties par environnement")
    args = parser.parse_args()

    configs = [
        ("lineworld", lambda: LineWorld()),
        ("gridworld", lambda: GridWorld()),
        ("tictactoe", lambda: TicTacToe()),
        ("colorpop", lambda: ColorPop(height=8, width=8, num_colors=4)),
    ]

    print(f"Random simulation benchmark ({args.episodes} episodes)")
    print("-" * 72)
    for name, ctor in configs:
        total_time, gps = benchmark_env(ctor, args.episodes)
        print(f"{name:10s} | total_time={total_time:.4f}s | games_per_second={gps:.2f}")


if __name__ == "__main__":
    main()
