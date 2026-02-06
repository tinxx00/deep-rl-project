"""
ColorPop: Jeu de type puzzle avec des bulles de couleurs.

Le joueur doit cliquer sur des groupes de bulles de même couleur adjacentes.
Plus le groupe est grand, plus le score est élevé.
Le but est de faire le score maximum en vidant la grille.

État: grille de couleurs (ex: 10x10)
Actions: cliquer sur une bulle (si fait partie d'un groupe ≥ 2)
Récompense: (taille_groupe - 2)^2 (règle standard de ColorPop)
"""
import numpy as np
from .base_env import BaseEnvironment
from typing import Set, Tuple


class ColorPop(BaseEnvironment):
    """Environnement ColorPop (puzzle de bulles)."""
    
    def __init__(self, height=10, width=10, num_colors=5):
        super().__init__()
        self.height = height
        self.width = width
        self.num_colors = num_colors
        
        self.grid = None
        self.score = 0
        
    def reset(self) -> np.ndarray:
        """Génère une nouvelle grille aléatoire."""
        self.grid = np.random.randint(1, self.num_colors + 1, 
                                      size=(self.height, self.width), 
                                      dtype=np.int8)
        self.score = 0
        self.done = False
        return self._get_state()
    
    def step(self, action: int):
        """
        Action: index de la case (row * width + col)
        """
        if self.done:
            raise RuntimeError("Episode terminé. Appelez reset().")
        
        row, col = action // self.width, action % self.width
        
        # Vérifier si l'action est légale
        if self.grid[row, col] == 0:  # Case vide
            return self._get_state(), -1.0, False, {'illegal_move': True}
        
        # Trouver le groupe connecté
        color = self.grid[row, col]
        group = self._find_connected_group(row, col, color)
        
        if len(group) < 2:
            # Pas de groupe valide
            return self._get_state(), -0.5, False, {'no_group': True}
        
        # Retirer le groupe et calculer la récompense
        for gy, gx in group:
            self.grid[gy, gx] = 0
        
        reward = (len(group) - 2) ** 2
        self.score += reward
        
        # Faire tomber les bulles
        self._apply_gravity()
        
        # Vérifier si le jeu est terminé
        if not self.get_legal_actions():
            self.done = True
            # Bonus si grille complètement vidée
            if np.all(self.grid == 0):
                reward += 100
        
        return self._get_state(), float(reward), self.done, {}
    
    def _find_connected_group(self, start_row: int, start_col: int, color: int) -> Set[Tuple[int, int]]:
        """Trouve tous les voisins connectés de même couleur (DFS)."""
        visited = set()
        stack = [(start_row, start_col)]
        
        while stack:
            row, col = stack.pop()
            if (row, col) in visited:
                continue
            if row < 0 or row >= self.height or col < 0 or col >= self.width:
                continue
            if self.grid[row, col] != color:
                continue
            
            visited.add((row, col))
            
            # Voisins (haut, bas, gauche, droite)
            stack.extend([
                (row - 1, col),
                (row + 1, col),
                (row, col - 1),
                (row, col + 1)
            ])
        
        return visited
    
    def _apply_gravity(self):
        """Fait tomber les bulles dans les colonnes."""
        for col in range(self.width):
            # Extraire les bulles non-vides de la colonne
            column = self.grid[:, col]
            non_zero = column[column != 0]
            
            # Remplir par des zéros en haut
            new_column = np.concatenate([
                np.zeros(self.height - len(non_zero), dtype=np.int8),
                non_zero
            ])
            self.grid[:, col] = new_column
    
    def _get_state(self) -> np.ndarray:
        """
        Encode l'état.
        Version simple: one-hot encoding de chaque case.
        Shape: (height * width * (num_colors + 1),)
        """
        # One-hot pour chaque case (0 = vide, 1-N = couleurs)
        state = np.zeros((self.height, self.width, self.num_colors + 1), dtype=np.float32)
        for i in range(self.height):
            for j in range(self.width):
                state[i, j, self.grid[i, j]] = 1.0
        return state.flatten()
    
    def get_legal_actions(self) -> list:
        """
        Retourne toutes les actions qui font partie d'un groupe ≥ 2.
        """
        legal = []
        checked = set()
        
        for i in range(self.height):
            for j in range(self.width):
                if self.grid[i, j] == 0:
                    continue
                if (i, j) in checked:
                    continue
                
                color = self.grid[i, j]
                group = self._find_connected_group(i, j, color)
                
                if len(group) >= 2:
                    # Toutes les cases du groupe sont des actions légales
                    for gy, gx in group:
                        legal.append(gy * self.width + gx)
                        checked.add((gy, gx))
        
        return legal
    
    def get_state_size(self) -> int:
        return self.height * self.width * (self.num_colors + 1)
    
    def get_action_size(self) -> int:
        return self.height * self.width
    
    def render(self, mode='human'):
        """Affiche la grille."""
        print(f"Score: {self.score}")
        for row in self.grid:
            print(' '.join(str(cell) if cell != 0 else '.' for cell in row))
        print()


if __name__ == "__main__":
    # Test rapide
    env = ColorPop(height=6, width=6, num_colors=3)
    state = env.reset()
    env.render()
    
    for step in range(20):
        legal_actions = env.get_legal_actions()
        if not legal_actions:
            print("Plus d'actions possibles!")
            break
        
        action = np.random.choice(legal_actions)
        state, reward, done, info = env.step(action)
        
        print(f"Step {step + 1}: Action {action}, Reward: {reward}")
        env.render()
        
        if done:
            print(f"Terminé! Score final: {env.score}")
            break
