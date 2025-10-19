import torch
from game import SnakeGame
from agent import Agent
from utils import plot

def train(max_games=100000, plateau_window=7000):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    plot_scores = []
    plot_mean_scores = []
    total_score = 0
    total_reward = 0
    record = 0
    best_mean_score = float('-inf')
    agent = Agent(device)
    game = SnakeGame(render=False)

    print(f"Starting training for up to {max_games} games...")
    print(f"Early stopping: Will stop if mean score doesn't improve over {plateau_window} games\n")
    
    while agent.n_games < max_games:
        state_old = agent.get_state(game)

        action = agent.get_action(state_old)

        reward, done, score = game.play_step(action)

        state_new = agent.get_state(game)

        agent.remember(state_old, action, reward, state_new, done)
        total_reward += reward

        if done:
            game.reset()
            agent.n_games += 1
            agent.train_long_memory()

            if score > record:
                record = score
                checkpoint_path = agent.model.save(checkpoint_num=agent.n_games)
                print(f'    New record! Saved checkpoint: {checkpoint_path}')

            plot_scores.append(score)
            total_score += score
            mean_score = total_score / agent.n_games
            plot_mean_scores.append(mean_score)
            mean_reward = total_reward / agent.n_games

            if agent.n_games % 50 == 0:
                print(f'Game {agent.n_games}/{max_games}, Score: {score}, Record: {record}, Mean Score: {mean_score:.2f}, Mean Reward: {mean_reward:.2f}, Epsilon: {agent.epsilon:.1f}')
                plot(plot_scores, plot_mean_scores)

            if agent.n_games >= plateau_window * 2:
                mean_score_window = sum(plot_mean_scores[-plateau_window:]) / plateau_window
                prev_mean_score_window = sum(plot_mean_scores[-plateau_window*2:-plateau_window]) / plateau_window
                
                if mean_score_window > best_mean_score:
                    best_mean_score = mean_score_window
                
                improvement = mean_score_window - prev_mean_score_window
                if improvement < -0.1 and mean_score_window < best_mean_score * 0.95:
                    print(f'\n✓ Early stopping triggered at game {agent.n_games}')
                    print(f'  Mean score over last {plateau_window} games: {mean_score_window:.2f}')
                    print(f'  Mean score over previous {plateau_window} games: {prev_mean_score_window:.2f}')
                    print(f'  Best mean score seen: {best_mean_score:.2f}')
                    print(f'  Performance decrease: {improvement:.4f}')
                    break

    print(f"\nTraining complete! Finished {agent.n_games} games. Final Mean Score: {total_score/agent.n_games:.2f}")
    plot(plot_scores, plot_mean_scores)

if __name__ == '__main__':
    train()