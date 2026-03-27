# Rapport — Rendu 1 (Template)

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
- [environments/line_world.py](environments/line_world.py)
- [environments/grid_world.py](environments/grid_world.py)
- [environments/tictactoe.py](environments/tictactoe.py)
- [environments/colorpop.py](environments/colorpop.py)

## 3) Agents comparés
- `RandomAgent` (baseline)
- `TabularQLearning`
- `DeepQLearning`

Fichiers :
- [agents/random_agent.py](agents/random_agent.py)
- [agents/tabular_qlearning.py](agents/tabular_qlearning.py)
- [agents/deep_qlearning.py](agents/deep_qlearning.py)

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
- [experiments/train.py](experiments/train.py)

Notebooks utilisés :
- [notebooks/environments/lineworld_models.ipynb](notebooks/environments/lineworld_models.ipynb)
- [notebooks/environments/gridworld_models.ipynb](notebooks/environments/gridworld_models.ipynb)
- [notebooks/environments/tictactoe_models.ipynb](notebooks/environments/tictactoe_models.ipynb)
- [notebooks/environments/colorpop_models.ipynb](notebooks/environments/colorpop_models.ipynb)

## 5) Résultats (à compléter)
### 5.1 LineWorld
- Meilleur modèle : **[À compléter]**
- Indicateurs clés : **[À compléter]**
- Observation : **[À compléter]**

### 5.2 GridWorld
- Meilleur modèle : **[À compléter]**
- Indicateurs clés : **[À compléter]**
- Observation : **[À compléter]**

### 5.3 TicTacToe
- Meilleur modèle (win rate) : **[À compléter]**
- Indicateurs clés : **[À compléter]**
- Observation : **[À compléter]**

### 5.4 ColorPop
- Meilleur modèle : **[À compléter]**
- Indicateurs clés : **[À compléter]**
- Observation : **[À compléter]**

## 6) Discussion
- Les méthodes tabulaires performent bien sur petits espaces discrets.
- Les méthodes profondes nécessitent plus de tuning hyperparamètres.
- Le multi-seeds réduit le risque de conclusions biaisées par un seul run.

## 7) Limites et perspectives
- Ajouter des algorithmes avancés (Double DQN, REINFORCE, PPO/A2C, etc.).
- Améliorer la stabilité de `DeepQLearning` selon les environnements.
- Harmoniser complètement les protocoles de benchmark entre notebooks.

## 8) Conclusion
Le rendu 1 valide une base expérimentale complète : environnements, baseline, agents comparés et premiers résultats analysés.

---

## Annexe A — Commandes utiles
Installation dépendances :
- `pip install -r requirements.txt`

Lancement entraînement (exemple) :
- `python experiments/train.py --env lineworld --agent random --episodes 1000`

Lancement GUI (exemple) :
- `python run_gui.py`
