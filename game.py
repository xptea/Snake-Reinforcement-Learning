import pygame
import random
import numpy as np

BLACK = (0, 0, 0)
WHITE = (255, 255, 255)
RED = (200, 0, 0)
BLUE = (0, 0, 255)

class SnakeGame:
    def __init__(self, w=640, h=480, render=True):
        self.w = w
        self.h = h
        self.block_size = 20
        self.render = render
        if self.render:
            pygame.init()
            self.display = pygame.display.set_mode((self.w, self.h))
            pygame.display.set_caption('Snake')
            self.clock = pygame.time.Clock()
        self.reset()

    def reset(self):
        self.direction = 0
        self.head = [self.w // 2, self.h // 2]
        self.snake = [self.head[:]]
        self.food = self._place_food()
        self.score = 0
        self.game_over = False
        self.frame_iteration = 0

    def _place_food(self):
        while True:
            x = random.randint(0, (self.w - self.block_size) // self.block_size) * self.block_size
            y = random.randint(0, (self.h - self.block_size) // self.block_size) * self.block_size
            food_pos = [x, y]
            if food_pos not in self.snake:
                return food_pos

    def play_step(self, action):
        self.frame_iteration += 1
        
        prev_distance = abs(self.head[0] - self.food[0]) + abs(self.head[1] - self.food[1])
        
        self._move(action)
        
        new_distance = abs(self.head[0] - self.food[0]) + abs(self.head[1] - self.food[1])
        
        reward = 1.0
        reward -= 0.01
        
        if self._is_collision() or self.frame_iteration > 100 * len(self.snake):
            self.game_over = True
            reward = -50
            return reward, self.game_over, self.score
        
        if self.head == self.food:
            self.score += 1
            reward = 50
            self.food = self._place_food()
        else:
            self.snake.pop(0)
            if new_distance < prev_distance:
                reward += 2.0
            elif new_distance > prev_distance:
                reward -= 1.0
        
        if self.render:
            self._update_ui()
            self.clock.tick(10)
        return reward, self.game_over, self.score

    def _move(self, action):
        clock_wise = [0, 1, 2, 3]
        idx = clock_wise.index(self.direction)
        if action == 0:
            new_dir = clock_wise[idx]
        elif action == 1:
            new_dir = clock_wise[(idx - 1) % 4]
        elif action == 2:
            new_dir = clock_wise[(idx + 1) % 4]
        self.direction = new_dir
        x, y = self.head
        if new_dir == 0:
            x += self.block_size
        elif new_dir == 1:
            y += self.block_size
        elif new_dir == 2:
            x -= self.block_size
        elif new_dir == 3:
            y -= self.block_size
        self.head = [x, y]
        self.snake.append(self.head)

    def _is_collision(self):
        if self.head[0] < 0 or self.head[0] >= self.w or self.head[1] < 0 or self.head[1] >= self.h:
            return True
        if self.head in self.snake[:-1]:
            return True
        return False

    def get_state(self):
        state = [
            self.head[0] / self.w,
            self.head[1] / self.h,
            self.food[0] / self.w,
            self.food[1] / self.h,
            float(self.direction == 0),
            float(self.direction == 1),
            float(self.direction == 2),
            float(self.direction == 3),
            float(self._is_danger(self.direction)),
            float(self._is_danger((self.direction - 1) % 4)),
            float(self._is_danger((self.direction + 1) % 4)),
            float((self.food[0] - self.head[0]) / self.w),
            float((self.food[1] - self.head[1]) / self.h),
            float(len(self.snake) / 100.0),
        ]
        return np.array(state, dtype=np.float32)

    def _is_danger(self, direction):
        x, y = self.head
        if direction == 0:
            x += self.block_size
        elif direction == 1:
            y += self.block_size
        elif direction == 2:
            x -= self.block_size
        elif direction == 3:
            y -= self.block_size
        if x < 0 or x >= self.w or y < 0 or y >= self.h:
            return 1
        if [x, y] in self.snake:
            return 1
        return 0

    def _update_ui(self):
        self.display.fill(BLACK)
        for pt in self.snake:
            pygame.draw.rect(self.display, BLUE, pygame.Rect(pt[0], pt[1], self.block_size, self.block_size))
        pygame.draw.rect(self.display, RED, pygame.Rect(self.food[0], self.food[1], self.block_size, self.block_size))
        pygame.display.flip()