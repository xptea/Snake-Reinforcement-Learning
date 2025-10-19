# Snake RL

A Deep Reinforcement Learning (DQN) agent that learns to play Snake using PyTorch.

## Features

- DQN agent with experience replay and target network for stable learning
- Pygame-based Snake game environment
- CUDA GPU support for faster training
- Automatic model saving, early stopping, and training progress plotting
- Test scripts for manual play and model evaluation

## Installation

1. Install UV: https://github.com/astral-sh/uv
2. Clone the repository: `git clone <repo-url>`
3. Navigate to the directory: `cd snake_rl`
4. Install dependencies: `uv sync`

## Requirements

- Python 3.12
- CUDA-compatible GPU (optional, but recommended for speed)

## Usage

### Training

Run the training script:

```bash
uv run python main.py
```

The agent trains until early stopping criteria are met (e.g., no improvement in mean score over a window of games). Models are saved in the `models/` directory.

### Testing a Trained Model

Test a saved model:

```bash
uv run python test_model.py --model model_checkpoint_1000.pth --num_games 10
```

### Manual Play

Play the game manually:

```bash
uv run python test_game.py
```

Use arrow keys to move, Q to quit.

## Project Structure

- `main.py`: Training script with early stopping
- `game.py`: Snake game environment and state/reward logic
- `agent.py`: DQN agent implementation
- `model.py`: Neural network model and trainer
- `utils.py`: Plotting utilities
- `test_game.py`: Manual play script
- `test_model.py`: Model testing script
- `models/`: Directory for saved models

## Agent Details

### Inputs (State Features)

The agent receives a 14-dimensional state vector:

1. Normalized head x position (`head[0] / w`)
2. Normalized head y position (`head[1] / h`)
3. Normalized food x position (`food[0] / w`)
4. Normalized food y position (`food[1] / h`)
5. Direction right (1 if `direction == 0`, else 0)
6. Direction down (1 if `direction == 1`, else 0)
7. Direction left (1 if `direction == 2`, else 0)
8. Direction up (1 if `direction == 3`, else 0)
9. Danger straight ahead (1 if collision in current direction, else 0)
10. Danger left (1 if collision in left direction, else 0)
11. Danger right (1 if collision in right direction, else 0)
12. Normalized food x distance from head (`(food[0] - head[0]) / w`)
13. Normalized food y distance from head (`(food[1] - head[1]) / h`)
14. Normalized snake length (`len(snake) / 100.0`)

### Rewards and Penalties

- **Base reward**: +1.0 per step
- **Step penalty**: -0.01 per step
- **Eating food**: +50
- **Closer to food**: +2.0
- **Farther from food**: -1.0
- **Collision or timeout**: -50

## Dependencies

- pygame
- torch (with CUDA support)
- torchvision
- torchaudio
- numpy
- matplotlib
