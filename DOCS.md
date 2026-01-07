# Tic-Tac-Toe AI Training Documentation

This documentation explains how to configure game rules, train the AI agent, and configure the score function for the tic-tac-toe reinforcement learning system.

## Table of Contents

1. [Overview](#overview)
2. [Installing Dependencies](#installing-dependencies)
3. [Configuring Game Rules](#configuring-game-rules)
4. [Configuring Score Function (Rewards)](#configuring-score-function-rewards)
5. [Training the AI](#training-the-ai)
6. [Advanced Configuration](#advanced-configuration)
7. [Using Trained Models](#using-trained-models)

---

## Overview

This project implements a self-training reinforcement learning system for tic-tac-toe using:
- **Python** for the main programming language
- **TensorFlow/Keras** for the neural network
- **Deep Q-Network (DQN)** algorithm for reinforcement learning
- **Self-play** mechanism for training

The system consists of:
- `tic_tac_toe_game.py`: Game environment with configurable rules
- `train_tic_tac_toe.py`: Training script with DQN agent and self-play trainer
- `DOCS.md`: This documentation file

---

## Installing Dependencies

Before running the training script, install the required dependencies:

```bash
pip install tensorflow numpy
```

For TensorFlow with GPU support (optional):
```bash
pip install tensorflow-gpu
```

---

## Configuring Game Rules

Game rules are configured when creating the `TicTacToeGame` instance. The constructor accepts the following parameters:

### Game Rule Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `board_size` | int | 3 | Size of the game board (creates board_size × board_size grid) |
| `win_length` | int | 3 | Number of consecutive marks required to win |

### Example: Standard 3×3 Tic-Tac-Toe

```python
from tic_tac_toe_game import TicTacToeGame

game = TicTacToeGame(
    board_size=3,      # 3×3 board
    win_length=3       # Need 3 in a row to win
)
```

### Example: Larger Board (e.g., 5×5 with 4 in a row)

```python
game = TicTacToeGame(
    board_size=5,      # 5×5 board
    win_length=4       # Need 4 in a row to win
)
```

### Example: Extended Tic-Tac-Toe (e.g., 4×4 with 3 in a row)

```python
game = TicTacToeGame(
    board_size=4,      # 4×4 board
    win_length=3       # Need 3 in a row to win
)
```

**Note:** Make sure `win_length <= board_size`. Larger boards require more training time.

---

## Configuring Score Function (Rewards)

The score function determines the rewards the AI receives for different game outcomes. These rewards guide the learning process.

### Reward Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `reward_win` | float | 1.0 | Reward when the agent wins |
| `reward_draw` | float | 0.0 | Reward when the game ends in a draw |
| `reward_lose` | float | -1.0 | Reward when the agent loses |
| `reward_invalid` | float | -0.1 | Penalty for attempting an invalid move |
| `reward_step` | float | 0.0 | Reward/penalty for each valid move (can be negative for time penalty) |

### Reward Configuration Strategies

#### Strategy 1: Balanced Rewards (Recommended)
Encourages winning while penalizing losing:

```python
game = TicTacToeGame(
    reward_win=1.0,        # High reward for winning
    reward_draw=0.0,       # Neutral for draws
    reward_lose=-1.0,      # Penalty for losing
    reward_invalid=-0.1,   # Small penalty for invalid moves
    reward_step=0.0        # No per-step reward
)
```

#### Strategy 2: Win-Focused Training
Strongly prioritizes winning:

```python
game = TicTacToeGame(
    reward_win=10.0,       # Very high reward for winning
    reward_draw=-0.5,      # Slight penalty for draws
    reward_lose=-5.0,      # Strong penalty for losing
    reward_invalid=-0.2,   # Penalty for invalid moves
    reward_step=0.0
)
```

#### Strategy 3: Time Penalty
Encourages winning quickly:

```python
game = TicTacToeGame(
    reward_win=1.0,
    reward_draw=0.0,
    reward_lose=-1.0,
    reward_invalid=-0.1,
    reward_step=-0.01      # Small penalty for each move (encourages efficiency)
)
```

#### Strategy 4: Draw-Favorable
Encourages avoiding losses (more defensive):

```python
game = TicTacToeGame(
    reward_win=1.0,
    reward_draw=0.5,       # Positive reward for draws (better than losing)
    reward_lose=-2.0,      # Strong penalty for losing
    reward_invalid=-0.1,
    reward_step=0.0
)
```

### Important Notes on Reward Configuration

1. **Relative Magnitudes Matter**: The AI learns based on the relative differences between rewards. If `reward_win = 1.0` and `reward_lose = -1.0`, the difference is 2.0. This is a common starting point.

2. **Avoid Extreme Values**: Very large or very small rewards can cause training instability. Keep rewards in a reasonable range (e.g., -10 to 10).

3. **Invalid Move Penalty**: Should be negative but smaller in magnitude than losing (e.g., `-0.1` vs `-1.0`). This discourages invalid moves without overwhelming the learning signal.

4. **Step Rewards**: Can be used to encourage faster games (negative) or longer games (positive). Use with caution as it may interfere with the primary goal of winning.

---

## Training the AI

### Basic Training

The simplest way to train is to run the training script with default settings:

```bash
python train_tic_tac_toe.py
```

This will:
- Train for 10,000 episodes
- Save models every 1,000 episodes
- Evaluate performance every 100 episodes
- Save models in the `models/` directory

### Custom Training Configuration

Modify the `main()` function in `train_tic_tac_toe.py` or create your own training script:

```python
from tic_tac_toe_game import TicTacToeGame
from train_tic_tac_toe import DQNAgent, SelfPlayTrainer

# 1. Configure the game rules
game = TicTacToeGame(
    board_size=3,
    win_length=3,
    reward_win=1.0,
    reward_draw=0.0,
    reward_lose=-1.0,
    reward_invalid=-0.1,
    reward_step=0.0
)

# 2. Configure the AI agent
agent = DQNAgent(
    board_size=3,           # Must match game board_size
    learning_rate=0.001,    # How fast the agent learns (lower = more stable)
    gamma=0.95,             # Discount factor for future rewards (0-1)
    epsilon=1.0,            # Initial exploration rate (1.0 = fully random)
    epsilon_min=0.01,       # Minimum exploration rate
    epsilon_decay=0.995,    # Decay rate per episode
    memory_size=10000,      # Size of experience replay buffer
    batch_size=64,          # Batch size for training
    use_target_network=True, # Use target network for stability
    target_update_freq=10   # Update target network every N episodes
)

# 3. Configure the trainer
trainer = SelfPlayTrainer(
    agent=agent,
    game=game,
    episodes=10000,         # Number of training episodes
    save_freq=1000,         # Save model every N episodes
    eval_freq=100,          # Evaluate every N episodes
    eval_games=10,          # Number of games for evaluation
    save_dir="models"       # Directory to save models
)

# 4. Start training
stats = trainer.train()
```

### Agent Hyperparameters Explained

| Parameter | Description | Typical Range | Effect |
|-----------|-------------|---------------|--------|
| `learning_rate` | Neural network learning rate | 0.0001 - 0.01 | Higher = faster but less stable learning |
| `gamma` | Discount factor | 0.9 - 0.99 | Higher = values future rewards more |
| `epsilon` | Initial exploration | 0.5 - 1.0 | Higher = more random initial exploration |
| `epsilon_min` | Minimum exploration | 0.01 - 0.1 | Lower = more exploitation in later training |
| `epsilon_decay` | Exploration decay | 0.99 - 0.999 | Higher = slower exploration decay |
| `memory_size` | Replay buffer size | 5000 - 50000 | Larger = more diverse experiences |
| `batch_size` | Training batch size | 32 - 128 | Larger = more stable but slower updates |
| `use_target_network` | Use target network | True/False | True = more stable, recommended |

### Training Process

During training, you'll see output like:

```
Episode 100/10000 | Avg Reward: 0.125 | Avg Length: 6.50 | Epsilon: 0.951
Evaluation | Win Rate: 45.00% | Draw Rate: 35.00% | Loss Rate: 20.00%
```

**What to expect:**
- **Early episodes**: High exploration, random play, negative average rewards
- **Mid training**: Increasing win rate, decreasing loss rate
- **Late training**: High win rate, stable performance

### Training Tips

1. **Start with defaults**: The default configuration is a good starting point.

2. **Monitor evaluation metrics**: The evaluation shows how well the agent plays against itself. Aim for:
   - Win rate > 40% (for self-play, higher is better)
   - Low loss rate

3. **Adjust if training is too slow**:
   - Increase `learning_rate` (e.g., 0.001 → 0.003)
   - Decrease `epsilon_decay` (e.g., 0.995 → 0.99)

4. **Adjust if training is unstable**:
   - Decrease `learning_rate` (e.g., 0.001 → 0.0005)
   - Ensure `use_target_network=True`
   - Increase `batch_size` (e.g., 64 → 128)

5. **For larger boards**: Increase `episodes`, `memory_size`, and training time.

---

## Advanced Configuration

### Custom Neural Network Architecture

To modify the neural network, edit the `_build_model()` method in `DQNAgent`:

```python
def _build_model(self) -> keras.Model:
    model = keras.Sequential([
        layers.Input(shape=(self.state_size,)),
        layers.Dense(256, activation='relu'),  # Larger first layer
        layers.Dropout(0.2),                    # Add dropout for regularization
        layers.Dense(128, activation='relu'),
        layers.Dense(64, activation='relu'),
        layers.Dense(self.action_size, activation='linear')
    ])
    # ... rest of the code
```

### Resume Training from Saved Model

```python
agent = DQNAgent(...)
agent.load("models/model_episode_5000.h5")  # Load existing model

trainer = SelfPlayTrainer(agent=agent, game=game, episodes=10000, ...)
trainer.train()  # Continue training
```

### Training Against a Different Strategy

You can modify the `play_episode()` method in `SelfPlayTrainer` to train against different strategies:

```python
# Example: Train against a random player
def play_episode_random_opponent(self):
    state = self.game.reset()
    while not self.game.game_over:
        valid_moves_mask = self.game.get_valid_moves_mask()
        if self.game.current_player == Player.X:
            # Agent's turn
            action = self.agent.act(state, valid_moves_mask, training=True)
        else:
            # Random opponent's turn
            valid_actions = np.where(valid_moves_mask == 1.0)[0]
            action = np.random.choice(valid_actions)
        
        row, col = self.game.action_to_move(action)
        valid, reward, done = self.game.make_move(row, col)
        # ... rest of the logic
```

---

## Using Trained Models

### Loading a Trained Model

After training, you can load and use a trained model:

```python
from tic_tac_toe_game import TicTacToeGame
from train_tic_tac_toe import DQNAgent

# Create the game (must match training configuration)
game = TicTacToeGame(
    board_size=3,
    win_length=3,
    reward_win=1.0,
    reward_draw=0.0,
    reward_lose=-1.0
)

# Create agent with same configuration as training
agent = DQNAgent(
    board_size=3,
    learning_rate=0.001,
    epsilon=0.0,  # No exploration when playing
    epsilon_min=0.0
)

# Load the trained model
agent.load("models/model_final.h5")

# Play a game
state = game.reset()
game.render()

while not game.game_over:
    valid_moves_mask = game.get_valid_moves_mask()
    action = agent.act(state, valid_moves_mask, training=False)  # Greedy policy
    row, col = game.action_to_move(action)
    game.make_move(row, col)
    state = game.get_state()
    game.render()

print(f"Game Over! Winner: {game.winner}")
```

### Playing Against the AI

Here's a complete example for interactive play:

```python
from tic_tac_toe_game import TicTacToeGame, Player
from train_tic_tac_toe import DQNAgent

def play_against_ai(model_path="models/model_final.h5"):
    game = TicTacToeGame()
    agent = DQNAgent(board_size=3, epsilon=0.0, epsilon_min=0.0)
    agent.load(model_path)
    
    print("You are X, AI is O")
    game.render()
    
    while not game.game_over:
        if game.current_player == Player.X:
            # Human player's turn
            try:
                move = input("Enter your move (row col, e.g., '1 2'): ")
                row, col = map(int, move.split())
                valid, reward, done = game.make_move(row, col)
                if not valid:
                    print("Invalid move! Try again.")
                    continue
            except:
                print("Invalid input! Use format: row col")
                continue
        else:
            # AI's turn
            state = game.get_state()
            valid_moves_mask = game.get_valid_moves_mask()
            action = agent.act(state, valid_moves_mask, training=False)
            row, col = game.action_to_move(action)
            game.make_move(row, col)
            print(f"AI plays: ({row}, {col})")
        
        game.render()
    
    if game.winner == Player.X:
        print("You won!")
    elif game.winner == Player.O:
        print("AI won!")
    else:
        print("Draw!")

# Run interactive game
play_against_ai()
```

### Evaluating Model Performance

Test your trained model's performance:

```python
from tic_tac_toe_game import TicTacToeGame, Player
from train_tic_tac_toe import DQNAgent
import random

def evaluate_model(model_path, num_games=100):
    game = TicTacToeGame()
    agent = DQNAgent(board_size=3, epsilon=0.0, epsilon_min=0.0)
    agent.load(model_path)
    
    wins = 0
    draws = 0
    losses = 0
    
    for _ in range(num_games):
        game.reset()
        agent_player = Player.X if random.random() < 0.5 else Player.O
        
        while not game.game_over:
            state = game.get_state()
            valid_moves_mask = game.get_valid_moves_mask()
            action = agent.act(state, valid_moves_mask, training=False)
            row, col = game.action_to_move(action)
            game.make_move(row, col)
        
        if game.winner == agent_player:
            wins += 1
        elif game.winner is None:
            draws += 1
        else:
            losses += 1
    
    print(f"Results after {num_games} games:")
    print(f"Wins: {wins} ({wins/num_games*100:.1f}%)")
    print(f"Draws: {draws} ({draws/num_games*100:.1f}%)")
    print(f"Losses: {losses} ({losses/num_games*100:.1f}%)")

evaluate_model("models/model_final.h5")
```

### Using the PyQt GUI Application

A graphical user interface is provided for playing against the trained AI interactively.

#### Running the GUI

Install dependencies (TensorFlow, NumPy, PyQt5):

```bash
pip install -r requirements.txt
```

Then run:

```bash
python play_tic_tac_toe_gui.py
```

#### Features

- **Visual Game Board**: 3×3 grid with clickable cells
- **Player Selection**: Choose whether you go first or the AI goes first
- **Real-time Updates**: See moves instantly with colored markers
- **Game Status**: Clear indicators for game state and turn
- **New Game**: Start a new game with player selection
- **Reset**: Reset current game keeping the same first player

#### How to Use

1. **Start the Application**: Run `python play_tic_tac_toe_gui.py`
2. **Select First Player**: When you click "New Game", a dialog appears asking:
   - **You (Human) First**: You play as X and make the first move
   - **CPU (AI) First**: AI plays as O and makes the first move
3. **Make Moves**: Click on any empty cell to place your mark (X)
4. **Watch AI**: After your move, the AI automatically makes its move
5. **Game Over**: When the game ends, a message box shows the result
6. **Play Again**: Click "New Game" to start a new game

#### Model Path

The GUI automatically looks for trained models in:
- `models/model_final.h5` (default)
- Other `.h5` files in the `models/` directory

If no model is found, the AI will use random play (untrained agent).

#### Custom Model Path

To use a specific model, modify the `model_path` in `play_tic_tac_toe_gui.py`:

```python
def main():
    app = QApplication(sys.argv)
    model_path = "models/model_episode_5000.h5"  # Your specific model
    window = TicTacToeGUI(model_path)
    window.show()
    sys.exit(app.exec_())
```

---

## Troubleshooting

### Common Issues

1. **Out of Memory Error**
   - Reduce `memory_size` in `DQNAgent`
   - Reduce `batch_size`
   - Reduce number of training episodes

2. **Model Not Learning**
   - Check reward configuration (rewards might be too small/large)
   - Increase `learning_rate`
   - Ensure `epsilon_decay` is appropriate
   - Verify game rules are correct

3. **Training Too Slow**
   - Reduce number of episodes for initial testing
   - Decrease `batch_size`
   - Use GPU if available
   - Reduce `memory_size` and `eval_freq`

4. **Invalid Move Errors**
   - Ensure `valid_moves_mask` is correctly passed to `act()`
   - Check that action is within valid range

5. **Model Performance Plateaus**
   - Try different reward configurations
   - Increase model complexity (more layers/neurons)
   - Train for more episodes
   - Adjust exploration parameters

---

## File Structure

```
.
├── tic_tac_toe_game.py      # Game environment
├── train_tic_tac_toe.py     # Training script
├── play_tic_tac_toe_gui.py  # PyQt5 GUI for playing against AI
├── requirements.txt          # Python dependencies
├── DOCS.md                  # This documentation
└── models/                  # Saved models (created during training)
    ├── model_episode_1000.h5
    ├── model_episode_2000.h5
    └── model_final.h5
```

---

## Quick Start Guide

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Run training:**
   ```bash
   python train_tic_tac_toe.py
   ```

3. **Play against AI (GUI):**
   ```bash
   python play_tic_tac_toe_gui.py
   ```
   Then select who goes first and start playing!

4. **Use trained model programmatically:**
   ```python
   from tic_tac_toe_game import TicTacToeGame
   from train_tic_tac_toe import DQNAgent
   
   agent = DQNAgent(board_size=3, epsilon=0.0)
   agent.load("models/model_final.h5")
   # ... play games as shown in examples above
   ```

---

## References

- **DQN Algorithm**: Deep Q-Network from "Playing Atari with Deep Reinforcement Learning" (Mnih et al., 2013)
- **TensorFlow/Keras**: https://www.tensorflow.org/
- **Reinforcement Learning**: https://spinningup.openai.com/

---

## License

This code is provided for educational purposes. Feel free to modify and experiment!

---

**Happy Training!** 🎮🤖