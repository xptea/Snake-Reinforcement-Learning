import pygame
from game import SnakeGame

def main():
    game = SnakeGame(render=True)
    clock = pygame.time.Clock()
    
    print("Use arrow keys to move the snake")
    print("Q to quit")
    
    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_q:
                    return
        
        keys = pygame.key.get_pressed()
        action = [0, 0, 0]
        
        if keys[pygame.K_UP]:
            if game.direction != 1:
                game.direction = 3
        elif keys[pygame.K_DOWN]:
            if game.direction != 3:
                game.direction = 1
        elif keys[pygame.K_LEFT]:
            if game.direction != 0:
                game.direction = 2
        elif keys[pygame.K_RIGHT]:
            if game.direction != 2:
                game.direction = 0
        
        reward, done, score = game.play_step(0)
        
        print(f"Score: {score}, Reward: {reward}, Done: {done}")
        
        if done:
            print(f"Game Over! Final Score: {score}")
            game.reset()
        
        clock.tick(10)

if __name__ == '__main__':
    main()