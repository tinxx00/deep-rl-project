# Deep Reinforcement Learning Project

Projet M2 IABD - Évaluation d'algorithmes de Deep RL

## 🎮 Environnements

- **Tests**: LineWorld, GridWorld, TicTacToe
- **Principal**: ColorPop (mode solo)

## 🤖 Algorithmes à implémenter

- [x] Random
- [ ] TabularQLearning
- [ ] DeepQLearning
- [ ] DoubleDeepQLearning
- [ ] DoubleDeepQLearning + Experience Replay
- [ ] DoubleDeepQLearning + Prioritized Experience Replay
- [ ] REINFORCE
- [ ] REINFORCE + mean baseline
- [ ] REINFORCE + Critic
- [ ] PPO A2C
- [ ] Random Rollout
- [ ] MCTS (UCT)
- [ ] Expert Apprentice
- [ ] AlphaZero
- [ ] MuZero
- [ ] MuZero stochastique

## 📊 Métriques à collecter

- Score moyen après 1k, 10k, 100k, 1M parties
- Temps moyen par coup
- Longueur moyenne des parties (si variable)

## 🚀 Installation

```bash
pip install -r requirements.txt
```

## 🎯 Utilisation

### Tester un environnement
```bash
python experiments/train.py --env lineworld --agent random --episodes 1000
```

### Lancer la GUI
```bash
python gui/game_viewer.py --env colorpop --agent human
```

## 📁 Structure

```
deep-rl-project/
├── environments/    # Tous les environnements de jeu
├── agents/          # Tous les algorithmes RL
├── gui/             # Interface graphique
├── utils/           # Métriques et visualisation
├── experiments/     # Scripts d'entraînement
└── models/          # Modèles sauvegardés
```

## 📅 Échéances

- **29/03/2026**: Rendu étape 1 (environnements + agent random)
- **26/04/2026**: Rendu final (tous algos + rapport)

## 👥 Équipe

- Membre 1
- Membre 2
- Membre 3
