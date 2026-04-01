"""
TicTacToe: Jeu du Morpion contre un adversaire aléatoire.

État: grille 3x3 (0=vide, 1=joueur, -1=adversaire)
Actions: placer son symbole dans une case (0-8)
Récompense: +1 si victoire, -1 si défaite, 0 si nul
"""
import numpy as np
from .base_env import BaseEnvironment


class TicTacToe(BaseEnvironment):
    """Environnement TicTacToe (Morpion)."""
    
    def __init__(self, opponent='random'):
        super().__init__()
        self.board = None
        self.current_player = 1  # 1 = agent, -1 = adversaire
        self.opponent = opponent  # 'random' pour l'instant
        
    def reset(self) -> np.ndarray:
        """Réinitialise le plateau."""
        self.board = np.zeros((3, 3), dtype=np.int8)
        self.current_player = 1
        self.done = False
        return self._get_state()
    
    def step(self, action: int):
        """
        Action: index de 0 à 8 (row * 3 + col)
        """
        if self.done:
            raise RuntimeError("Episode terminé. Appelez reset().")
        
        if action not in self.get_legal_actions():
            # Action illégale = pénalité et fin
            self.done = True
            return self._get_state(), -1.0, True, {'illegal_move': True, 'action_mask': self.get_action_mask()}
        
        # Jouer le coup de l'agent
        row, col = action // 3, action % 3
        self.board[row, col] = 1
        
        # Vérifier victoire/nul
        winner = self._check_winner()
        if winner == 1:
            self.done = True
            return self._get_state(), 1.0, True, {'action_mask': self.get_action_mask()}
        elif winner == -1:
            self.done = True
            return self._get_state(), -1.0, True, {'action_mask': self.get_action_mask()}
        elif self._is_full():
            self.done = True
            return self._get_state(), 0.0, True, {'action_mask': self.get_action_mask()}
        
        # Tour de l'adversaire
        opponent_action = self._opponent_move()
        if opponent_action is not None:
            row, col = opponent_action // 3, opponent_action % 3
            self.board[row, col] = -1
            
            # Vérifier victoire/nul après adversaire
            winner = self._check_winner()
            if winner == 1:
                self.done = True
                return self._get_state(), 1.0, True, {'action_mask': self.get_action_mask()}
            elif winner == -1:
                self.done = True
                return self._get_state(), -1.0, True, {'action_mask': self.get_action_mask()}
            elif self._is_full():
                self.done = True
                return self._get_state(), 0.0, True, {'action_mask': self.get_action_mask()}
        
        return self._get_state(), 0.0, False, {'action_mask': self.get_action_mask()}
    
    def _opponent_move(self):
        """Adversaire aléatoire."""
        legal = self.get_legal_actions()
        if len(legal) == 0:
            return None
        return np.random.choice(legal)
    
    def _check_winner(self):
        """Retourne 1 si joueur gagne, -1 si adversaire, 0 sinon."""
        # Lignes
        for i in range(3):
            if abs(self.board[i].sum()) == 3:
                return self.board[i, 0]
        
        # Colonnes
        for j in range(3):
            if abs(self.board[:, j].sum()) == 3:
                return self.board[0, j]
        
        # Diagonales
        if abs(self.board.trace()) == 3:
            return self.board[0, 0]
        if abs(np.fliplr(self.board).trace()) == 3:
            return self.board[0, 2]
        
        return 0
    
    def _is_full(self):
        """Vérifie si le plateau est plein."""
        return np.all(self.board != 0)
    
    def _get_state(self) -> np.ndarray:
        """Encode l'état + numéro du joueur courant dans un vecteur aplati."""
        board_flat = self.board.flatten().astype(np.float32)
        player_id = np.array([1.0], dtype=np.float32)  # agent = joueur +1
        return np.concatenate([board_flat, player_id])
    
    def get_legal_actions(self) -> list:
        """Retourne les cases vides."""
        return list(np.argwhere(self.board.flatten() == 0).flatten())
    
    def get_state_size(self) -> int:
        return 10
    
    def get_action_size(self) -> int:
        return 9
    
    def render(self, mode='human'):
        """Affiche le plateau."""
        symbols = {0: '.', 1: 'X', -1: 'O'}
        for row in self.board:
            print(' '.join(symbols[cell] for cell in row))
        print()


if __name__ == "__main__":
    # Test rapide
    env = TicTacToe()
    state = env.reset()
    env.render()
    
    for _ in range(10):
        legal_actions = env.get_legal_actions()
        if not legal_actions:
            break
        action = np.random.choice(legal_actions)
        state, reward, done, info = env.step(action)
        env.render()
        print(f"Action: {action}, Reward: {reward}")
        if done:
            print("Terminé!")
            break
