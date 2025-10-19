import torch
from game import SnakeGame
from agent import Agent
import argparse
import os
import pygame

def test_model(num_games=10, render=True, model_path=None, device=None):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    agent = Agent(device)
    if model_path:
        full_path = os.path.join('./models', model_path)
        agent.model.load(full_path)
        print(f"Loaded model from {full_path}")
    
    game = SnakeGame(render=render, w=640, h=480)
    
    scores = []
    
    for game_num in range(num_games):
        score = 0
        state = agent.get_state(game)
        step_count = 0
        max_steps = 2000
        
        while True:
            try:
                if render:
                    for event in pygame.event.get():
                        if event.type == pygame.QUIT:
                            pygame.quit()
                            return
                
                state_tensor = torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(device)
                with torch.no_grad():
                    prediction = agent.model(state_tensor)
                action = torch.argmax(prediction).item()
                
                reward, done, score = game.play_step(action)
                state = agent.get_state(game)
                step_count += 1
                
                if done or step_count >= max_steps:
                    if step_count >= max_steps:
                        print(f"Game {game_num + 1} reached max steps ({max_steps}), ending.")
                    scores.append(score)
                    print(f"Game {game_num + 1}: Score = {score}")
                    game.reset()
                    break
                
            except Exception as e:
                print(f"Error in game {game_num + 1}: {e}")
                scores.append(score)
                game.reset()
                break
    
    print(f"\nAverage Score: {sum(scores) / len(scores):.2f}")
    print(f"Max Score: {max(scores)}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Test the Snake RL model.')
    parser.add_argument('--model', type=str, help='Model filename in models/ directory (e.g., model_checkpoint_1000.pth)')
    parser.add_argument('--num_games', type=int, default=10, help='Number of games to test')
    parser.add_argument('--no-render', action='store_true', help='Disable rendering the game')
    parser.add_argument('--cpu', action='store_true', help='Force using CPU instead of GPU')
    args = parser.parse_args()
    
    device = torch.device("cpu") if args.cpu else None
    render = not args.no_render
    test_model(num_games=args.num_games, render=render, model_path=args.model, device=device)