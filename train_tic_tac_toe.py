"""
Tic-Tac-Toe Self-Training Script using Reinforcement Learning
Uses TensorFlow/Keras with DQN (Deep Q-Network) algorithm
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from collections import deque
import random
import pickle
import os
from tic_tac_toe_game import TicTacToeGame, Player


class DQNAgent:
    """
    Deep Q-Network Agent for playing Tic-Tac-Toe.
    """
    
    def __init__(self, board_size: int = 3, learning_rate: float = 0.001,
                 gamma: float = 0.95, epsilon: float = 1.0, epsilon_min: float = 0.01,
                 epsilon_decay: float = 0.995, memory_size: int = 10000,
                 batch_size: int = 64, use_target_network: bool = True,
                 target_update_freq: int = 10):
        """
        Initialize the DQN Agent.
        
        Args:
            board_size: Size of the game board
            learning_rate: Learning rate for the neural network
            gamma: Discount factor for future rewards
            epsilon: Initial exploration rate (1.0 = fully random)
            epsilon_min: Minimum exploration rate
            epsilon_decay: Decay rate for epsilon after each episode
            memory_size: Size of replay memory buffer
            batch_size: Batch size for training
            use_target_network: Whether to use a target network for stability
            target_update_freq: Frequency of target network updates
        """
        self.board_size = board_size
        self.state_size = board_size * board_size
        self.action_size = board_size * board_size
        self.learning_rate = learning_rate
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.memory_size = memory_size
        self.batch_size = batch_size
        self.use_target_network = use_target_network
        self.target_update_freq = target_update_freq
        self.update_counter = 0
        
        # Replay memory
        self.memory = deque(maxlen=memory_size)
        
        # Build neural networks
        self.model = self._build_model()
        if self.use_target_network:
            self.target_model = self._build_model()
            self.update_target_network()
    
    def _build_model(self) -> keras.Model:
        """Build the neural network model."""
        model = keras.Sequential([
            layers.Input(shape=(self.state_size,)),
            layers.Dense(256, activation='relu'),  # Increased from 128
            layers.Dense(128, activation='relu'),
            layers.Dense(64, activation='relu'),
            layers.Dense(self.action_size, activation='linear')
        ])
        
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=self.learning_rate),
            loss='mse'
        )
        return model
    
    def update_target_network(self):
        """Copy weights from main model to target model."""
        if self.use_target_network:
            self.target_model.set_weights(self.model.get_weights())
    
    def remember(self, state: np.ndarray, action: int, reward: float,
                 next_state: np.ndarray, done: bool):
        """Store experience in replay memory."""
        self.memory.append((state, action, reward, next_state, done))
    
    def act(self, state: np.ndarray, valid_moves_mask: np.ndarray,
            training: bool = True) -> int:
        """
        Choose an action using epsilon-greedy policy.
        
        Args:
            state: Current game state
            valid_moves_mask: Mask of valid moves (1 for valid, 0 for invalid)
            training: Whether in training mode (affects epsilon-greedy)
            
        Returns:
            Selected action index
        """
        if training and np.random.random() <= self.epsilon:
            # Random exploration: choose from valid moves only
            valid_actions = np.where(valid_moves_mask == 1.0)[0]
            return np.random.choice(valid_actions)
        
        # Exploitation: use neural network
        state_tensor = tf.convert_to_tensor([state], dtype=tf.float32)
        q_values = self.model(state_tensor, training=False)[0].numpy()
        
        # Mask invalid moves by setting their Q-values to very negative
        q_values = np.where(valid_moves_mask == 1.0, q_values, -np.inf)
        
        return np.argmax(q_values)
    
    def replay(self):
        """Train the model on a batch of experiences from memory."""
        if len(self.memory) < self.batch_size:
            return
        
        batch = random.sample(self.memory, self.batch_size)
        states = np.array([e[0] for e in batch])
        actions = np.array([e[1] for e in batch])
        rewards = np.array([e[2] for e in batch])
        next_states = np.array([e[3] for e in batch])
        dones = np.array([e[4] for e in batch])
        
        # Current Q values
        current_q_values = self.model(states, training=False).numpy()
        
        # Next Q values from target network
        if self.use_target_network:
            next_q_values = self.target_model(next_states, training=False).numpy()
        else:
            next_q_values = self.model(next_states, training=False).numpy()
        
        # Compute target Q values
        target_q_values = current_q_values.copy()
        for i in range(self.batch_size):
            if dones[i]:
                target_q_values[i][actions[i]] = rewards[i]
            else:
                target_q_values[i][actions[i]] = rewards[i] + self.gamma * np.max(next_q_values[i])
        
        # Train the model
        self.model.fit(states, target_q_values, epochs=1, verbose=0, batch_size=self.batch_size)
        
        # Update target network periodically
        if self.use_target_network:
            self.update_counter += 1
            if self.update_counter % self.target_update_freq == 0:
                self.update_target_network()
        
        # Decay epsilon
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
    
    def save(self, filepath: str):
        """Save the model to file."""
        self.model.save(filepath)
        # Save additional agent state
        agent_state = {
            'epsilon': self.epsilon,
            'board_size': self.board_size,
            'learning_rate': self.learning_rate,
            'gamma': self.gamma
        }
        with open(filepath.replace('.h5', '_agent.pkl'), 'wb') as f:
            pickle.dump(agent_state, f)
    
    def load(self, filepath: str):
        """Load the model from file."""
        self.model = keras.models.load_model(filepath)
        if self.use_target_network:
            self.update_target_network()
        # Load additional agent state
        agent_file = filepath.replace('.h5', '_agent.pkl')
        if os.path.exists(agent_file):
            with open(agent_file, 'rb') as f:
                agent_state = pickle.load(f)
                self.epsilon = agent_state.get('epsilon', self.epsilon_min)


class SelfPlayTrainer:
    """
    Trainer that uses self-play to train the agent.
    """
    
    def __init__(self, agent: DQNAgent, game: TicTacToeGame,
                 episodes: int = 10000, save_freq: int = 1000,
                 eval_freq: int = 100, eval_games: int = 10,
                 save_dir: str = "models"):
        """
        Initialize the self-play trainer.
        
        Args:
            agent: DQN agent to train
            game: Game environment
            episodes: Number of training episodes
            save_freq: Frequency of model saving
            eval_freq: Frequency of evaluation
            eval_games: Number of games to play during evaluation
            save_dir: Directory to save models
        """
        self.agent = agent
        self.game = game
        self.episodes = episodes
        self.save_freq = save_freq
        self.eval_freq = eval_freq
        self.eval_games = eval_games
        self.save_dir = save_dir
        
        # Create save directory
        os.makedirs(save_dir, exist_ok=True)
        
        # Statistics
        self.stats = {
            'episode_rewards': [],
            'episode_lengths': [],
            'win_rate': [],
            'draw_rate': [],
            'loss_rate': []
        }
    
    def play_episode(self, render: bool = False) -> dict:
        """
        Play a single episode of self-play.
        
        Returns:
            Dictionary with episode statistics
        """
        state = self.game.reset()
        total_reward = 0
        steps = 0
        player_rewards = {Player.X: 0, Player.O: 0}
        
        # Track last agent move for final reward update
        last_agent_state = None
        last_agent_action = None
        last_agent_next_state = None
        
        # Flip a coin to decide which player uses the agent (for fairness)
        agent_player = Player.X if random.random() < 0.5 else Player.O
        opponent_player = Player.O if agent_player == Player.X else Player.X
        
        # For opponent, we'll use the same agent but with lower epsilon (more exploitation)
        opponent_agent = self.agent
        
        while not self.game.game_over:
            valid_moves_mask = self.game.get_valid_moves_mask()

            # Track who is about to move (before game switches players)
            mover = self.game.current_player

            # Determine which agent to use
            if mover == agent_player:
                # Use training agent
                action = self.agent.act(state, valid_moves_mask, training=True)
            else:
                # Use opponent (can be same agent or different strategy)
                action = opponent_agent.act(state, valid_moves_mask, training=False)

            row, col = self.game.action_to_move(action)
            valid, reward, done = self.game.make_move(row, col)
            
            if render:
                self.game.render()
            
            if valid:
                next_state = self.game.get_state()
                steps += 1
                
                # Store experience only for moves made by the agent
                agent_moved = (mover == agent_player)
                agent_reward = reward if agent_moved else -reward

                if agent_moved:
                    # Track last agent move for final reward update
                    last_agent_state = state.copy()
                    last_agent_action = action
                    last_agent_next_state = next_state.copy()
                    
                    # Remember the experience from the agent's perspective
                    # Use step reward for now, will update with final reward if game ends
                    self.agent.remember(state, action, agent_reward, next_state, done)

                    # Train the agent
                    self.agent.replay()
                
                state = next_state
                
                if self.game.current_player == opponent_player:
                    player_rewards[agent_player] += agent_reward
                else:
                    player_rewards[opponent_player] += reward
                
                total_reward = player_rewards[agent_player]
        
        # Final reward adjustment - add final outcome reward to last agent move
        if self.game.winner == agent_player:
            final_reward = self.game.reward_win
        elif self.game.winner == opponent_player:
            final_reward = self.game.reward_lose
        else:
            final_reward = self.game.reward_draw
        
        # Update the last agent move with final reward if we have it
        if last_agent_state is not None:
            # Add final reward experience (this gives stronger signal for win/loss/draw)
            final_agent_reward = final_reward
            self.agent.remember(
                last_agent_state, 
                last_agent_action, 
                final_agent_reward, 
                last_agent_next_state, 
                True
            )
            # Train once more with the final reward
            self.agent.replay()
        
        return {
            'reward': total_reward,
            'steps': steps,
            'winner': self.game.winner,
            'agent_player': agent_player,
            'final_reward': final_reward
        }
    
    def evaluate(self) -> dict:
        """
        Evaluate the agent by playing against itself.
        
        Returns:
            Dictionary with evaluation statistics
        """
        wins = 0
        draws = 0
        losses = 0
        
        for _ in range(self.eval_games):
            state = self.game.reset()
            agent_player = Player.X if random.random() < 0.5 else Player.O
            
            while not self.game.game_over:
                valid_moves_mask = self.game.get_valid_moves_mask()
                # Use greedy policy (no exploration)
                action = self.agent.act(state, valid_moves_mask, training=False)
                row, col = self.game.action_to_move(action)
                self.game.make_move(row, col)
                state = self.game.get_state()
            
            if self.game.winner == agent_player:
                wins += 1
            elif self.game.winner is None:
                draws += 1
            else:
                losses += 1
        
        return {
            'win_rate': wins / self.eval_games,
            'draw_rate': draws / self.eval_games,
            'loss_rate': losses / self.eval_games
        }
    
    def train(self):
        """Main training loop."""
        print(f"Starting training for {self.episodes} episodes...")
        print(f"Initial epsilon: {self.agent.epsilon}")
        
        for episode in range(self.episodes):
            episode_stats = self.play_episode()
            
            self.stats['episode_rewards'].append(episode_stats['reward'])
            self.stats['episode_lengths'].append(episode_stats['steps'])
            
            # Print progress
            if (episode + 1) % 100 == 0:
                avg_reward = np.mean(self.stats['episode_rewards'][-100:])
                avg_length = np.mean(self.stats['episode_lengths'][-100:])
                print(f"Episode {episode + 1}/{self.episodes} | "
                      f"Avg Reward: {avg_reward:.3f} | "
                      f"Avg Length: {avg_length:.2f} | "
                      f"Epsilon: {self.agent.epsilon:.3f}")
            
            # Evaluation
            if (episode + 1) % self.eval_freq == 0:
                eval_stats = self.evaluate()
                self.stats['win_rate'].append(eval_stats['win_rate'])
                self.stats['draw_rate'].append(eval_stats['draw_rate'])
                self.stats['loss_rate'].append(eval_stats['loss_rate'])
                print(f"Evaluation | Win Rate: {eval_stats['win_rate']:.2%} | "
                      f"Draw Rate: {eval_stats['draw_rate']:.2%} | "
                      f"Loss Rate: {eval_stats['loss_rate']:.2%}")
            
            # Save model
            if (episode + 1) % self.save_freq == 0:
                model_path = os.path.join(self.save_dir, f"model_episode_{episode + 1}.h5")
                self.agent.save(model_path)
                print(f"Model saved to {model_path}")
        
        # Final save
        final_path = os.path.join(self.save_dir, "model_final.h5")
        self.agent.save(final_path)
        print(f"\nTraining complete! Final model saved to {final_path}")
        
        return self.stats


def main():
    """Main training function with improved configuration."""
    # Game configuration - Adjusted rewards to favor winning over drawing
    game = TicTacToeGame(
        board_size=3,
        win_length=3,
        reward_win=2.0,        # Increased from 1.0 to encourage winning
        reward_draw=-0.1,       # Slight penalty for draws (was 0.0)
        reward_lose=-1.0,
        reward_invalid=-0.1,
        reward_step=0.0
    )
    
    # Agent configuration - Improved exploration settings
    agent = DQNAgent(
        board_size=3,
        learning_rate=0.001,
        gamma=0.95,
        epsilon=1.0,
        epsilon_min=0.05,       # Increased from 0.01 to maintain exploration
        epsilon_decay=0.9995,  # Slower decay (was 0.995) to explore longer
        memory_size=20000,      # Increased from 10000 for more diverse experiences
        batch_size=64,
        use_target_network=True,
        target_update_freq=10
    )
    
    # Trainer configuration - More episodes for better learning
    trainer = SelfPlayTrainer(
        agent=agent,
        game=game,
        episodes=20000,         # Increased from 10000 for better convergence
        save_freq=1000,
        eval_freq=100,
        eval_games=20,          # Increased from 10 for more reliable evaluation
        save_dir="models"
    )
    
    # Start training
    stats = trainer.train()
    
    # Print final statistics
    print("\n" + "="*50)
    print("Final Statistics:")
    print(f"Average Reward (last 100): {np.mean(stats['episode_rewards'][-100:]):.3f}")
    print(f"Average Episode Length: {np.mean(stats['episode_lengths']):.2f}")
    if stats['win_rate']:
        print(f"Final Win Rate: {stats['win_rate'][-1]:.2%}")
        print(f"Final Draw Rate: {stats['draw_rate'][-1]:.2%}")


if __name__ == "__main__":
    main()

