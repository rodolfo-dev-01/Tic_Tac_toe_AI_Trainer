"""
Tic-Tac-Toe Game Environment
Configurable game rules for reinforcement learning training
"""

import numpy as np
from typing import Tuple, List, Optional
from enum import IntEnum


class Player(IntEnum):
    """Player representation"""
    EMPTY = 0
    X = 1
    O = -1


class TicTacToeGame:
    """
    Tic-Tac-Toe game environment with configurable rules.
    """
    
    def __init__(self, board_size: int = 3, win_length: int = 3, 
                 reward_win: float = 1.0, reward_draw: float = 0.0, 
                 reward_lose: float = -1.0, reward_invalid: float = -0.1,
                 reward_step: float = 0.0):
        """
        Initialize the game environment.
        
        Args:
            board_size: Size of the game board (default: 3x3)
            win_length: Number of consecutive marks to win (default: 3)
            reward_win: Reward for winning a game
            reward_draw: Reward for a draw
            reward_lose: Reward for losing a game
            reward_invalid: Reward for invalid move
            reward_step: Reward for each valid step (can be negative for time penalty)
        """
        self.board_size = board_size
        self.win_length = win_length
        self.reward_win = reward_win
        self.reward_draw = reward_draw
        self.reward_lose = reward_lose
        self.reward_invalid = reward_invalid
        self.reward_step = reward_step
        
        self.reset()
    
    def reset(self) -> np.ndarray:
        """Reset the game board."""
        self.board = np.zeros((self.board_size, self.board_size), dtype=int)
        self.current_player = Player.X
        self.game_over = False
        self.winner = None
        self.move_count = 0
        return self.get_state()
    
    def get_state(self) -> np.ndarray:
        """
        Get the current game state as a flat array.
        Returns: Flattened board representation
        """
        return self.board.flatten()
    
    def get_state_3d(self) -> np.ndarray:
        """
        Get the current game state as a 3D array (better for CNN).
        Shape: (board_size, board_size, 2) - channels for X and O
        """
        state = np.zeros((self.board_size, self.board_size, 2))
        state[:, :, 0] = (self.board == Player.X).astype(float)
        state[:, :, 1] = (self.board == Player.O).astype(float)
        return state
    
    def is_valid_move(self, row: int, col: int) -> bool:
        """Check if a move is valid."""
        return (0 <= row < self.board_size and 
                0 <= col < self.board_size and 
                self.board[row, col] == Player.EMPTY and
                not self.game_over)
    
    def make_move(self, row: int, col: int) -> Tuple[bool, float, bool]:
        """
        Make a move on the board.
        
        Args:
            row: Row index
            col: Column index
            
        Returns:
            Tuple of (valid_move, reward, game_over)
        """
        if not self.is_valid_move(row, col):
            return False, self.reward_invalid, False
        
        # Make the move
        self.board[row, col] = self.current_player
        self.move_count += 1
        
        # Check for win or draw
        won = self._check_win(row, col)
        
        if won:
            self.game_over = True
            self.winner = self.current_player
            reward = self.reward_win
        elif self.move_count >= self.board_size * self.board_size:
            # Draw
            self.game_over = True
            reward = self.reward_draw
        else:
            reward = self.reward_step
        
        # Switch player
        self.current_player = Player.O if self.current_player == Player.X else Player.X
        
        return True, reward, self.game_over
    
    def _check_win(self, row: int, col: int) -> bool:
        """Check if the last move resulted in a win."""
        player = self.board[row, col]
        
        # Check row
        count = 0
        for c in range(self.board_size):
            if self.board[row, c] == player:
                count += 1
            else:
                count = 0
            if count >= self.win_length:
                return True
        
        # Check column
        count = 0
        for r in range(self.board_size):
            if self.board[r, col] == player:
                count += 1
            else:
                count = 0
            if count >= self.win_length:
                return True
        
        # Check main diagonal
        count = 0
        diag_start_row = row - min(row, col)
        diag_start_col = col - min(row, col)
        for i in range(self.board_size - max(diag_start_row, diag_start_col)):
            r, c = diag_start_row + i, diag_start_col + i
            if self.board[r, c] == player:
                count += 1
            else:
                count = 0
            if count >= self.win_length:
                return True
        
        # Check anti-diagonal
        count = 0
        diag_start_row = row + col
        if diag_start_row < self.board_size:
            for i in range(diag_start_row + 1):
                r, c = diag_start_row - i, i
                if 0 <= r < self.board_size and 0 <= c < self.board_size:
                    if self.board[r, c] == player:
                        count += 1
                    else:
                        count = 0
                    if count >= self.win_length:
                        return True
        
        return False
    
    def get_valid_moves(self) -> List[Tuple[int, int]]:
        """Get list of valid move coordinates."""
        valid_moves = []
        for r in range(self.board_size):
            for c in range(self.board_size):
                if self.board[r, c] == Player.EMPTY:
                    valid_moves.append((r, c))
        return valid_moves
    
    def get_valid_moves_mask(self) -> np.ndarray:
        """Get a mask of valid moves as a flat array."""
        mask = np.zeros(self.board_size * self.board_size)
        for r, c in self.get_valid_moves():
            mask[r * self.board_size + c] = 1.0
        return mask
    
    def action_to_move(self, action: int) -> Tuple[int, int]:
        """Convert action index to (row, col) coordinates."""
        row = action // self.board_size
        col = action % self.board_size
        return row, col
    
    def move_to_action(self, row: int, col: int) -> int:
        """Convert (row, col) coordinates to action index."""
        return row * self.board_size + col
    
    def render(self):
        """Print the current board state."""
        print("\n" + "-" * (self.board_size * 4 - 1))
        for r in range(self.board_size):
            row_str = " | ".join([
                "X" if self.board[r, c] == Player.X 
                else "O" if self.board[r, c] == Player.O 
                else " " for c in range(self.board_size)
            ])
            print(f" {row_str} ")
            if r < self.board_size - 1:
                print("-" * (self.board_size * 4 - 1))
        print("-" * (self.board_size * 4 - 1) + "\n")
    
    def clone(self):
        """Create a deep copy of the game state."""
        new_game = TicTacToeGame(
            board_size=self.board_size,
            win_length=self.win_length,
            reward_win=self.reward_win,
            reward_draw=self.reward_draw,
            reward_lose=self.reward_lose,
            reward_invalid=self.reward_invalid,
            reward_step=self.reward_step
        )
        new_game.board = self.board.copy()
        new_game.current_player = self.current_player
        new_game.game_over = self.game_over
        new_game.winner = self.winner
        new_game.move_count = self.move_count
        return new_game

