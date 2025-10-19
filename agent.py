import torch
import random
import numpy as np
from collections import deque
from model import Linear_QNet, QTrainer

MAX_MEMORY = 100_000
BATCH_SIZE = 256
LR = 0.001
TARGET_UPDATE = 100

class Agent:
    def __init__(self, device):
        self.device = device
        self.n_games = 0
        self.epsilon = 0
        self.gamma = 0.99
        self.memory = deque(maxlen=MAX_MEMORY)
        self.model = Linear_QNet(14, 512, 3).to(device)
        self.target_model = Linear_QNet(14, 512, 3).to(device)
        self.target_model.load_state_dict(self.model.state_dict())
        self.target_model.eval()
        self.trainer = QTrainer(self.model, self.target_model, lr=LR, gamma=self.gamma, device=device)
        self.target_update_counter = 0

    def get_state(self, game):
        return game.get_state()

    def remember(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))

    def train_long_memory(self):
        if len(self.memory) > BATCH_SIZE:
            mini_sample = random.sample(self.memory, BATCH_SIZE)
        else:
            mini_sample = list(self.memory)

        states = np.array([item[0] for item in mini_sample])
        actions = np.array([item[1] for item in mini_sample])
        rewards = np.array([item[2] for item in mini_sample])
        next_states = np.array([item[3] for item in mini_sample])
        dones = np.array([item[4] for item in mini_sample])
        
        self.trainer.train_step(states, actions, rewards, next_states, dones)

        self.target_update_counter += 1
        if self.target_update_counter % TARGET_UPDATE == 0:
            self.target_model.load_state_dict(self.model.state_dict())

    def train_short_memory(self, state, action, reward, next_state, done):
        pass

    def get_action(self, state):
        self.epsilon = max(0.05, 1.0 - self.n_games * 0.0002)
        final_move = 0
        
        if random.random() < self.epsilon:
            final_move = random.randint(0, 2)
        else:
            state_tensor = torch.tensor(np.array(state), dtype=torch.float32).unsqueeze(0).to(self.device)
            self.model.eval()
            with torch.no_grad():
                prediction = self.model(state_tensor)
            self.model.train()
            final_move = torch.argmax(prediction).item()
        
        return final_move