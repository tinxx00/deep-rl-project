# Rapport — Rendu 1

## 1) Introduction
Ce projet compare plusieurs approches d’apprentissage par renforcement sur des environnements discrets.

**Objectif du rendu 1 :**
- implémenter les environnements,
- intégrer une baseline `Random`,
- lancer des expériences reproductibles,
- présenter des résultats comparatifs.

## 2) Environnements étudiés
- `LineWorld` : navigation 1D vers une cible.
- `GridWorld` : navigation 2D avec obstacles.
- `TicTacToe` : morpion contre adversaire aléatoire.
- `ColorPop` : puzzle de groupes de couleurs.

Fichiers :
- [environments/line_world.py](../environments/line_world.py)
- [environments/grid_world.py](../environments/grid_world.py)
- [environments/tictactoe.py](../environments/tictactoe.py)
- [environments/colorpop.py](../environments/colorpop.py)

## 3) Agents comparés
- `RandomAgent` (baseline)
- `TabularQLearning`
- `DeepQLearning`

Fichiers :
- [agents/random_agent.py](../agents/random_agent.py)
- [agents/tabular_qlearning.py](../agents/tabular_qlearning.py)
- [agents/deep_qlearning.py](../agents/deep_qlearning.py)

## 4) Protocole expérimental
- Entraînement puis évaluation séparée.
- Mode multi-seeds (5 seeds) quand disponible : meilleure robustesse statistique.
- Métriques utilisées :
  - reward moyen,
  - écart-type,
  - longueur moyenne d’épisode,
  - temps moyen par coup,
  - pour `TicTacToe` : `win_rate`, `lose_rate`, `draw_rate`.

Script principal :
- [experiments/train.py](../experiments/train.py)

Notebooks utilisés :
- [notebooks/environments/lineworld_models.ipynb](../notebooks/environments/lineworld_models.ipynb)
- [notebooks/environments/gridworld_models.ipynb](../notebooks/environments/gridworld_models.ipynb)
- [notebooks/environments/tictactoe_models.ipynb](../notebooks/environments/tictactoe_models.ipynb)
- [notebooks/environments/colorpop_models.ipynb](../notebooks/environments/colorpop_models.ipynb)

## 5) Résultats
### 5.1 LineWorld
- Meilleurs modèles : **TabularQLearning** et **DeepQLearning** (égalité)
- Indicateurs clés (évaluation) :
  - `TabularQLearning` : reward moyen ≈ `0.92`, longueur ≈ `9`
  - `DeepQLearning` : reward moyen ≈ `0.92`, longueur ≈ `9`
  - `Random` : reward moyen ≈ `-0.07`, longueur ≈ `43`
- Observation : les deux agents apprenants convergent vers une politique quasi optimale (aller directement vers la cible), alors que `Random` reste instable et moins efficace.

### 5.2 GridWorld
- Meilleur modèle : **TabularQLearning**
- Indicateurs clés (évaluation, agrégé multi-seeds) :
  - `TabularQLearning` : reward moyen ≈ `0.93`, longueur ≈ `8`
  - `DeepQLearning` : reward moyen ≈ `-1.00`, longueur ≈ `100` (timeout fréquent)
  - `Random` : reward moyen ≈ `-12.03`, longueur ≈ `79`
- Observation : sur cet environnement discret avec obstacles, l’approche tabulaire est la plus robuste avec les hyperparamètres actuels.

### 5.3 TicTacToe
- Meilleur modèle (win rate) : **TabularQLearning**
- Indicateurs clés (évaluation) :
  - `TabularQLearning` : `win_rate ≈ 0.88`, `lose_rate ≈ 0.03`, reward moyen ≈ `0.86`
  - `Random` : `win_rate ≈ 0.60`, `lose_rate ≈ 0.26`, reward moyen ≈ `0.34`
  - `DeepQLearning` : `win_rate ≈ 0.51`, `lose_rate ≈ 0.28`, reward moyen ≈ `0.24`
- Observation : l’agent tabulaire apprend une stratégie nettement supérieure contre l’adversaire aléatoire.

### 5.4 ColorPop
- Meilleur modèle : **Random** (écart très faible avec `DeepQLearning` selon les runs)
- Indicateurs clés (évaluation, agrégé multi-seeds) :
  - `DeepQLearning` : reward moyen ≈ `86.19`
  - `Random` : reward moyen ≈ `86.25`
  - `TabularQLearning` : reward moyen ≈ `71.58`
- Observation : `ColorPop` est plus difficile; avec la configuration actuelle, DQN est compétitif mais le gain par rapport à `Random` reste faible.

### 5.5 Simulation random (parties / seconde)
- Mesure réalisée avec [experiments/random_benchmark.py](../experiments/random_benchmark.py), `1000` épisodes.
- Résultats :
  - `lineworld` : `5407.27` parties/s
  - `gridworld` : `2898.87` parties/s
  - `tictactoe` : `6605.05` parties/s
  - `colorpop` : `528.47` parties/s
- Observation : `ColorPop` est naturellement le plus coûteux en calcul (état plus riche + logique de groupes).

## 6) Discussion
- Les méthodes tabulaires performent bien sur petits espaces discrets.
- Les méthodes profondes nécessitent plus de tuning hyperparamètres.
- Le multi-seeds réduit le risque de conclusions biaisées par un seul run.
- La GUI avec mode humain est opérationnelle pour les 4 environnements.

## 7) Limites et perspectives
- Ajouter des algorithmes avancés (Double DQN, REINFORCE, PPO/A2C, etc.).
- Améliorer la stabilité de `DeepQLearning` selon les environnements.
- Harmoniser complètement les protocoles de benchmark entre notebooks.
- Ajouter l’export systématique des résultats (CSV/JSON) pour chaque benchmark.

## 8) Conclusion
Le rendu 1 valide une base expérimentale complète :
- environnements implémentés,
- baseline `Random` et agents apprenants,
- benchmark random en parties/seconde,
- GUI avec joueur humain,
- spécifications d’encodage des états/actions.

Le projet est prêt pour la suite (stabilisation DQN + nouveaux algorithmes).

