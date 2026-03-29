# Spécifications des encodings (états et actions)

Ce document décrit le vecteur d'entrée du réseau (encoding de l'état) et l'encoding des actions pour chaque environnement.

## 1) LineWorld

- Fichier: [environments/line_world.py](../environments/line_world.py)

### État (input réseau)
- Type: vecteur one-hot de taille `N` (`N = size`, par défaut `10`).
- Signification: une seule case vaut `1` (position actuelle de l'agent), toutes les autres valent `0`.
- Exemple (agent en position 3, taille 10):
  - `[0, 0, 0, 1, 0, 0, 0, 0, 0, 0]`

Phrase courte: *L'input encode directement la position de l'agent sur la ligne via un one-hot.*

### Action
- Type: entier discret dans `{0, 1}`.
- Mapping:
  - `0`: aller à gauche
  - `1`: aller à droite
- Taille d'action (`action_size`): `2`.

Phrase courte: *L'action choisit simplement un déplacement gauche/droite.*

---

## 2) GridWorld

- Fichier: [environments/grid_world.py](../environments/grid_world.py)

### État (input réseau)
- Type: grille `(H, W)` aplatie en vecteur de taille `H*W` (par défaut `25`).
- Signification: cellule agent à `1`, le reste à `0`.
- Exemple (grille 5x5): vecteur de longueur 25 avec une unique valeur active.

Phrase courte: *L'input encode la position de l'agent dans la grille via un one-hot aplati.*

### Action
- Type: entier discret dans `{0, 1, 2, 3}`.
- Mapping:
  - `0`: haut
  - `1`: droite
  - `2`: bas
  - `3`: gauche
- Taille d'action (`action_size`): `4`.

Phrase courte: *L'action sélectionne une direction cardinale.*

---

## 3) TicTacToe

- Fichier: [environments/tictactoe.py](../environments/tictactoe.py)

### État (input réseau)
- Type: vecteur aplati de taille `9` (grille 3x3).
- Valeurs:
  - `0`: case vide
  - `1`: pion du joueur (agent)
  - `-1`: pion adversaire
- Exemple:
  - `[1, 0, -1, 0, 1, 0, 0, -1, 0]`

Phrase courte: *L'input décrit complètement le plateau par case (vide, joueur, adversaire).* 

### Action
- Type: entier discret dans `{0, ..., 8}`.
- Mapping: index de case (`row * 3 + col`).
- Taille d'action (`action_size`): `9`.

Phrase courte: *L'action choisit la case où poser le pion.*

---

## 4) ColorPop

- Fichier: [environments/colorpop.py](../environments/colorpop.py)

### État (input réseau)
- Type: one-hot par cellule, aplati.
- Shape avant flatten: `(height, width, num_colors + 1)`.
  - canal `0`: case vide
  - canaux `1..num_colors`: couleur de la bulle
- Taille finale: `height * width * (num_colors + 1)`.
  - Exemple par défaut GUI 8x8, 4 couleurs: `8*8*5 = 320`.

Phrase courte: *L'input encode pour chaque case la couleur (ou vide) via un one-hot multi-canaux.*

### Action
- Type: entier discret dans `{0, ..., height*width - 1}`.
- Mapping: index de case (`row * width + col`).
- Taille d'action (`action_size`): `height * width`.

Phrase courte: *L'action sélectionne la case cliquée pour tenter de supprimer son groupe.*

---

## Résumé compact (input réseau)

- LineWorld: `N`
- GridWorld: `H*W`
- TicTacToe: `9`
- ColorPop: `H*W*(C+1)`

Ces encodings sont ceux utilisés directement par les agents tabulaires/DQN du projet.
