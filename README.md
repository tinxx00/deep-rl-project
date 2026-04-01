# Deep RL Project — Rendu 1

Projet de Reinforcement Learning avec 4 environnements, une baseline `Random`, des agents d'apprentissage (`TabularQLearning`, `DeepQLearning`) et une GUI jouable en mode humain.

## 1) Objectif du projet

L'objectif est de construire une base RL complète :
- définir des environnements de jeu,
- standardiser leur interface (`reset`, `step`, actions légales, tailles état/action),
- comparer des agents,
- documenter l'encodage des états/actions (input réseau),
- fournir une démo rapide et une GUI.

---

## 2) Architecture du projet

### Dossiers principaux
- [environments/](environments/) : logique des jeux.
- [agents/](agents/) : politiques et algorithmes.
- [experiments/](experiments/) : scripts d'entraînement, évaluation et benchmark.
- [gui/](gui/) : visualisation Pygame + mode humain.
- [notebooks/](notebooks/) : analyses par environnement.
- [docs/](docs/) : rapport et spécifications d'encodage.

### Interfaces communes
- Environnements : [environments/base_env.py](environments/base_env.py)
  - `reset()`
  - `step(action)`
  - `get_legal_actions()`
  - `get_state_size()`
  - `get_action_size()`
- Agents : [agents/base_agent.py](agents/base_agent.py)
  - `select_action(state, legal_actions)`
  - `train(state, action, reward, next_state, done)`

Cette normalisation permet d'utiliser le même pipeline d'entraînement pour tous les jeux.

---

## 3) Environnements : comment ça marche

### 3.1 `LineWorld`
- Fichier : [environments/line_world.py](environments/line_world.py)
- Idée : couloir 1D de 5 cases, départ au centre.
- Boucle d'un épisode :
  1. `reset()` place l'agent au départ.
  2. `step(action)` applique un déplacement.
  3. Épisode terminal sur case victoire ou case défaite.
- Actions :
  - `0` = gauche
  - `1` = droite
- Encodage état : vecteur one-hot de taille `N`.
  - Exemple : position 2 sur 5 $\Rightarrow$ `[0,0,1,0,0]`.
- Récompense :
  - `+1.0` si but atteint
  - `-1.0` si défaite (ou timeout)
  - `0.0` sinon
- Fin d'épisode : victoire, défaite, ou `max_steps`.

### 3.2 `GridWorld`
- Fichier : [environments/grid_world.py](environments/grid_world.py)
- Idée : départ en haut-gauche, victoire sur un angle et défaite sur l'autre.
- Boucle d'un épisode :
  1. `reset()` positionne l'agent en haut à gauche.
  2. `step(action)` propose un mouvement.
  3. Si angle gagnant atteint : victoire.
  4. Si angle perdant atteint : défaite.
- Actions :
  - `0` = haut
  - `1` = droite
  - `2` = bas
  - `3` = gauche
- Encodage état : grille aplatie de taille `H*W` avec position agent en one-hot.
- Récompense :
  - `+1.0` sur but
  - `-3.0` sur terminal perdant
  - `-1.0` sur obstacle
  - `0.0` sinon
- Fin d'épisode : but, défaite, ou `max_steps` (timeout `-3.0`).

### 3.3 `TicTacToe`
- Fichier : [environments/tictactoe.py](environments/tictactoe.py)
- Idée : Morpion 3x3 contre adversaire random.
- Boucle d'un épisode :
  1. L'agent joue une case.
  2. Vérification victoire/nul.
  3. Si la partie continue, l'adversaire random joue.
  4. Nouvelle vérification victoire/nul.
- Actions : `0..8` (index de case `row*3+col`).
- Encodage état : vecteur taille `10`.
  - `0` = vide
  - `1` = agent
  - `-1` = adversaire
  - +1 valeur finale = numéro du joueur (`+1`)
- Récompense :
  - `+1.0` victoire agent
  - `-1.0` défaite
  - `0.0` match nul
  - `-1.0` coup illégal
- Fin d'épisode : victoire, défaite, ou plateau plein.

### 3.4 `ColorPop`
- Fichier : [environments/colorpop.py](environments/colorpop.py)
- Idée : puzzle de groupes adjacents de même couleur.
- Boucle d'un épisode :
  1. `reset()` génère une grille aléatoire.
  2. `step(action)` cible une case.
  3. Si groupe connecté de taille entre 2 et 5, suppression du groupe.
  4. Gravité verticale (les bulles tombent).
  5. Recommencer tant qu'il existe des coups légaux.
- Actions : `0..(H*W-1)` (index de case).
- Encodage état : one-hot par case avec canal vide + couleurs.
  - + joueur courant
  - + couleurs capturées par joueur
  - + masque d'actions autorisées (`-1` interdit, `+1` autorisé)
- Récompense :
  - Base : $(\text{taille\_groupe}-2)^2$
  - `-1.0` si action interdite
  - `+100` bonus si grille entièrement vidée
- Suivi interne : couleurs explosées + cellules capturées par couleur.
- Fin d'épisode : plus aucune action légale.

---

## 4) Agents

## 4.1 `RandomAgent` (baseline)
- Fichier : [agents/random_agent.py](agents/random_agent.py)
- Principe : choisit uniformément une action légale.
- Rôle : référence minimale pour valider la boucle RL et comparer les agents apprenants.

## 4.2 `TabularQLearning`
- Fichier : [agents/tabular_qlearning.py](agents/tabular_qlearning.py)
- Principe : table `Q(s,a)` + politique `epsilon-greedy`.
- Update :

$$
Q(s,a) \leftarrow Q(s,a) + \alpha \left[r + \gamma\max_{a'}Q(s',a') - Q(s,a)\right]
$$

- Efficace sur espaces d'états discrets de taille modérée.

## 4.3 `DeepQLearning` (DQN)
- Fichier : [agents/deep_qlearning.py](agents/deep_qlearning.py)
- Principe : réseau de neurones (MLP) pour approximer `Q(s,a)`.
- Composants : replay memory, mini-batches, loss MSE, optimiseur Adam.
- Plus flexible, mais plus sensible aux hyperparamètres.

---

## 5) Encodage des états et actions (vecteurs)

Spécification complète : intégrée dans ce README.

Résumé opérationnel :
- `LineWorld`
  - `state.shape = (N,)`
  - `action_size = 2`
- `GridWorld`
  - `state.shape = (H*W,)`
  - `action_size = 4`
- `TicTacToe`
  - `state.shape = (10,)`
  - `action_size = 9`
- `ColorPop`
  - `state.shape = (H*W*(C+1) + 1 + 2*C + H*W,)`
  - `action_size = H*W`

Interprétation :
1. l'environnement renvoie un vecteur `state` numérique,
2. l'agent calcule/choisit une action discrète `a`,
3. `step(a)` renvoie `(next_state, reward, done, info)`,
4. la transition est répétée jusqu'à `done=True`.

---

## 6) Expériences

### Script principal entraînement/évaluation
- [experiments/train.py](experiments/train.py)

Exemple :
- `python experiments/train.py --env lineworld --agent random --episodes 1000`

### Benchmark random (parties / seconde)
- [experiments/random_benchmark.py](experiments/random_benchmark.py)

Exemple :
- `python experiments/random_benchmark.py --episodes 1000`

---

## 7) GUI et mode humain

- Fichier : [gui/game_viewer.py](gui/game_viewer.py)
- Entrée : [run_gui.py](run_gui.py)

Exemples :
- `python run_gui.py --env lineworld --agent human`
- `python run_gui.py --env gridworld --agent human`
- `python run_gui.py --env tictactoe --agent human`
- `python run_gui.py --env colorpop --agent human`
- `python run_gui.py --env colorpop --agent human_vs_random` (même grille initiale, comparaison de score en fin de partie)

Contrôles :
- `ESPACE` : pause/play
- `R` : reset
- `ESC` : quitter
- humain :
  - GridWorld / LineWorld : flèches clavier
  - TicTacToe / ColorPop : clic souris

---

## 8) Notebooks

Notebooks de comparaison par environnement :
- [notebooks/environments/lineworld_models.ipynb](notebooks/environments/lineworld_models.ipynb)
- [notebooks/environments/gridworld_models.ipynb](notebooks/environments/gridworld_models.ipynb)
- [notebooks/environments/tictactoe_models.ipynb](notebooks/environments/tictactoe_models.ipynb)
- [notebooks/environments/colorpop_models.ipynb](notebooks/environments/colorpop_models.ipynb)

Notebook central (optionnel) :
- [notebooks/projet_reorganise.ipynb](notebooks/projet_reorganise.ipynb)

---

## 9) Installation

- `pip install -r requirements.txt`

Version Python recommandée : environnement virtuel local (`.venv`).

---

## 10) Livrables Rendu 1

- Code source.
- Rapport (fichier markdown/PDF du rendu final).
- Spécifications encodage : section 5 de ce README.
- Résultats/benchmarks/notebooks.
