"""
PyQt5 GUI for playing Tic-Tac-Toe against trained AI
"""

import sys
import numpy as np
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                             QHBoxLayout, QPushButton, QLabel, QMessageBox,
                             QDialog, QButtonGroup, QRadioButton)
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QFont, QPalette, QColor

from tic_tac_toe_game import TicTacToeGame, Player
from train_tic_tac_toe import DQNAgent


class PlayerSelectionDialog(QDialog):
    """Dialog to select who goes first."""
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Select First Player")
        self.setModal(True)
        self.resize(300, 150)
        
        layout = QVBoxLayout()
        
        label = QLabel("Who goes first?")
        label.setFont(QFont("Arial", 12, QFont.Bold))
        label.setAlignment(Qt.AlignCenter)
        layout.addWidget(label)
        
        self.button_group = QButtonGroup()
        
        self.human_first = QRadioButton("You (Human) First")
        self.human_first.setChecked(True)
        self.button_group.addButton(self.human_first, 0)
        layout.addWidget(self.human_first)
        
        self.cpu_first = QRadioButton("CPU (AI) First")
        self.button_group.addButton(self.cpu_first, 1)
        layout.addWidget(self.cpu_first)
        
        button_layout = QHBoxLayout()
        self.ok_button = QPushButton("Start Game")
        self.ok_button.clicked.connect(self.accept)
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.clicked.connect(self.reject)
        button_layout.addWidget(self.ok_button)
        button_layout.addWidget(self.cancel_button)
        
        layout.addLayout(button_layout)
        self.setLayout(layout)
    
    def get_selection(self):
        """Return True if human goes first, False if CPU goes first."""
        return self.human_first.isChecked()


class TicTacToeButton(QPushButton):
    """Custom button for tic-tac-toe cells."""
    
    def __init__(self, row, col, parent=None):
        super().__init__(parent)
        self.row = row
        self.col = col
        self.setMinimumSize(100, 100)
        self.setFont(QFont("Arial", 36, QFont.Bold))
        self.setText("")
        self.setEnabled(True)


class TicTacToeGUI(QMainWindow):
    """Main window for Tic-Tac-Toe game."""
    
    def __init__(self, model_path="models/model_final.h5"):
        super().__init__()
        self.model_path = model_path
        self.game = None
        self.agent = None
        self.buttons = []
        self.human_player = Player.X  # will be set per game start
        self.ai_player = Player.O
        self.human_turn = True
        self.game_active = False
        
        self.init_ui()
        self.load_ai_model()
        self.show_player_selection()
    
    def init_ui(self):
        """Initialize the user interface."""
        self.setWindowTitle("Tic-Tac-Toe - Play against AI")
        self.setGeometry(100, 100, 500, 600)
        
        # Central widget
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout()
        central_widget.setLayout(main_layout)
        
        # Title
        title = QLabel("Tic-Tac-Toe")
        title.setFont(QFont("Arial", 24, QFont.Bold))
        title.setAlignment(Qt.AlignCenter)
        main_layout.addWidget(title)
        
        # Status label
        self.status_label = QLabel("Loading AI model...")
        self.status_label.setFont(QFont("Arial", 12))
        self.status_label.setAlignment(Qt.AlignCenter)
        self.status_label.setStyleSheet("padding: 10px; background-color: #f0f0f0; border-radius: 5px;")
        main_layout.addWidget(self.status_label)
        
        # Game board
        board_widget = QWidget()
        board_layout = QVBoxLayout()
        board_widget.setLayout(board_layout)
        board_layout.setSpacing(5)
        
        self.buttons = []
        for row in range(3):
            row_layout = QHBoxLayout()
            row_layout.setSpacing(5)
            row_buttons = []
            for col in range(3):
                btn = TicTacToeButton(row, col)
                btn.clicked.connect(lambda checked, r=row, c=col: self.on_cell_clicked(r, c))
                row_buttons.append(btn)
                row_layout.addWidget(btn)
            self.buttons.append(row_buttons)
            board_layout.addLayout(row_layout)
        
        main_layout.addWidget(board_widget)
        main_layout.addStretch()
        
        # Control buttons
        control_layout = QHBoxLayout()
        
        self.new_game_btn = QPushButton("New Game")
        self.new_game_btn.setFont(QFont("Arial", 12))
        self.new_game_btn.clicked.connect(self.show_player_selection)
        control_layout.addWidget(self.new_game_btn)
        
        self.reset_btn = QPushButton("Reset Board")
        self.reset_btn.setFont(QFont("Arial", 12))
        self.reset_btn.clicked.connect(self.reset_game)
        control_layout.addWidget(self.reset_btn)
        
        main_layout.addLayout(control_layout)
        
        # Info label
        self.info_label = QLabel("You are X, AI is O")
        self.info_label.setFont(QFont("Arial", 10))
        self.info_label.setAlignment(Qt.AlignCenter)
        self.info_label.setStyleSheet("color: #666; padding: 5px;")
        main_layout.addWidget(self.info_label)
    
    def load_ai_model(self):
        """Load the trained AI model."""
        try:
            self.game = TicTacToeGame(
                board_size=3,
                win_length=3,
                reward_win=1.0,
                reward_draw=0.0,
                reward_lose=-1.0
            )
            
            self.agent = DQNAgent(
                board_size=3,
                epsilon=0.0,  # No exploration, pure exploitation
                epsilon_min=0.0
            )
            
            try:
                self.agent.load(self.model_path)
                self.status_label.setText("AI model loaded successfully! Click 'New Game' to start.")
            except Exception as e:
                self.status_label.setText(f"Warning: Could not load model. Using untrained agent. Error: {str(e)}")
                # Continue with untrained agent
            
            self.status_label.setStyleSheet("padding: 10px; background-color: #e8f5e9; border-radius: 5px;")
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to initialize game: {str(e)}")
            sys.exit(1)
    
    def show_player_selection(self):
        """Show dialog to select first player."""
        dialog = PlayerSelectionDialog(self)
        if dialog.exec_() == QDialog.Accepted:
            human_first = dialog.get_selection()
            self.start_new_game(human_first)
    
    def start_new_game(self, human_first=True):
        """Start a new game."""
        self.game.reset()
        # Assign marks based on who goes first
        if human_first:
            self.human_player = Player.X
            self.ai_player = Player.O
            self.human_turn = True
        else:
            self.human_player = Player.O
            self.ai_player = Player.X
            self.human_turn = False
        self.game_active = True
        
        # Reset all buttons
        for row in self.buttons:
            for btn in row:
                btn.setText("")
                btn.setEnabled(True)
                btn.setStyleSheet("")
        
        self.info_label.setText(f"You are {'X' if self.human_player == Player.X else 'O'}, AI is {'O' if self.human_player == Player.X else 'X'}")

        if human_first:
            self.status_label.setText("Your turn! Click on a cell to make your move.")
            self.status_label.setStyleSheet("padding: 10px; background-color: #fff3e0; border-radius: 5px;")
        else:
            self.status_label.setText("AI is thinking...")
            self.status_label.setStyleSheet("padding: 10px; background-color: #e3f2fd; border-radius: 5px;")
            # AI makes first move as X
            QTimer.singleShot(500, self.ai_move)  # Small delay for better UX
    
    def reset_game(self):
        """Reset the current game without changing first player."""
        self.start_new_game(self.human_turn)
    
    def on_cell_clicked(self, row, col):
        """Handle cell button click."""
        if not self.game_active or not self.human_turn:
            return
        
        if not self.game.is_valid_move(row, col):
            return
        
        # Make human move
        valid, reward, done = self.game.make_move(row, col)
        if valid:
            self.update_button(row, col, self.human_player)
            self.human_turn = False
            
            if done:
                self.handle_game_over()
            else:
                self.status_label.setText("AI is thinking...")
                self.status_label.setStyleSheet("padding: 10px; background-color: #e3f2fd; border-radius: 5px;")
                # Disable all buttons while AI thinks
                self.set_buttons_enabled(False)
                # AI makes move after a short delay
                QTimer.singleShot(500, self.ai_move)
    
    def ai_move(self):
        """Make AI move."""
        if not self.game_active or self.human_turn:
            return
        
        if self.game.game_over:
            return
        
        state = self.game.get_state()
        valid_moves_mask = self.game.get_valid_moves_mask()
        
        # Get AI action
        action = self.agent.act(state, valid_moves_mask, training=False)
        row, col = self.game.action_to_move(action)
        
        # Make AI move
        valid, reward, done = self.game.make_move(row, col)
        if valid:
            self.update_button(row, col, self.ai_player)
            self.human_turn = True
            
            if done:
                self.handle_game_over()
            else:
                self.status_label.setText("Your turn! Click on a cell to make your move.")
                self.status_label.setStyleSheet("padding: 10px; background-color: #fff3e0; border-radius: 5px;")
                # Re-enable buttons for human
                self.set_buttons_enabled(True)
    
    def update_button(self, row, col, player):
        """Update button with player's mark."""
        btn = self.buttons[row][col]
        if player == Player.X:
            btn.setText("X")
            btn.setStyleSheet("color: #2196F3; background-color: #E3F2FD;")
        elif player == Player.O:
            btn.setText("O")
            btn.setStyleSheet("color: #F44336; background-color: #FFEBEE;")
        btn.setEnabled(False)
    
    def set_buttons_enabled(self, enabled):
        """Enable or disable all buttons."""
        for row in self.buttons:
            for btn in row:
                if btn.text() == "":  # Only enable/disable empty cells
                    btn.setEnabled(enabled)
    
    def handle_game_over(self):
        """Handle game over state."""
        self.game_active = False
        self.set_buttons_enabled(False)
        
        if self.game.winner == self.human_player:
            self.status_label.setText("🎉 Congratulations! You won!")
            self.status_label.setStyleSheet("padding: 10px; background-color: #c8e6c9; border-radius: 5px; color: #2e7d32;")
            QMessageBox.information(self, "Game Over", "Congratulations! You won!")
        elif self.game.winner == self.ai_player:
            self.status_label.setText("😔 AI won! Better luck next time.")
            self.status_label.setStyleSheet("padding: 10px; background-color: #ffcdd2; border-radius: 5px; color: #c62828;")
            QMessageBox.information(self, "Game Over", "AI won! Better luck next time.")
        else:
            self.status_label.setText("🤝 It's a draw!")
            self.status_label.setStyleSheet("padding: 10px; background-color: #fff9c4; border-radius: 5px; color: #f57f17;")
            QMessageBox.information(self, "Game Over", "It's a draw!")


def main():
    """Main function to run the GUI application."""
    import sys
    import os
    
    app = QApplication(sys.argv)
    
    # Try to find model file
    model_path = "models/model_final.h5"
    if not os.path.exists(model_path):
        # Try alternative paths
        if os.path.exists("../models/model_final.h5"):
            model_path = "../models/model_final.h5"
        else:
            # List available models
            model_dir = "models"
            if os.path.exists(model_dir):
                models = [f for f in os.listdir(model_dir) if f.endswith('.h5')]
                if models:
                    model_path = os.path.join(model_dir, models[-1])  # Use latest model
                    print(f"Using model: {model_path}")
                else:
                    print("Warning: No trained model found. The AI will use random play.")
            else:
                print("Warning: No models directory found. The AI will use random play.")
    
    window = TicTacToeGUI(model_path)
    window.show()
    
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()

