import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import os

class Linear_QNet(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.linear1 = nn.Linear(input_size, hidden_size)
        self.bn1 = nn.BatchNorm1d(hidden_size)
        self.linear2 = nn.Linear(hidden_size, hidden_size)
        self.bn2 = nn.BatchNorm1d(hidden_size)
        self.linear3 = nn.Linear(hidden_size, hidden_size)
        self.bn3 = nn.BatchNorm1d(hidden_size)
        self.linear4 = nn.Linear(hidden_size, output_size)
        self.dropout = nn.Dropout(0.1)

    def forward(self, x):
        x = F.relu(self.bn1(self.linear1(x)))
        x = self.dropout(x)
        x = F.relu(self.bn2(self.linear2(x)))
        x = self.dropout(x)
        x = F.relu(self.bn3(self.linear3(x)))
        x = self.dropout(x)
        x = self.linear4(x)
        return x

    def save(self, file_name='model.pth', checkpoint_num=None):
        model_folder_path = './models'
        if not os.path.exists(model_folder_path):
            os.makedirs(model_folder_path)
        
        if checkpoint_num is not None:
            file_name = f'model_checkpoint_{checkpoint_num}.pth'
        
        file_path = os.path.join(model_folder_path, file_name)
        torch.save(self.state_dict(), file_path)
        return file_path

    def load(self, file_path):
        self.load_state_dict(torch.load(file_path, weights_only=True))
        self.eval()

class QTrainer:
    def __init__(self, model, target_model, lr, gamma, device):
        self.device = device
        self.lr = lr
        self.gamma = gamma
        self.model = model
        self.target_model = target_model
        self.optimizer = optim.Adam(model.parameters(), lr=self.lr)
        self.criterion = nn.MSELoss()

    def train_step(self, state, action, reward, next_state, done):
        state = torch.tensor(np.array(state), dtype=torch.float32).to(self.device)
        next_state = torch.tensor(np.array(next_state), dtype=torch.float32).to(self.device)
        action = torch.tensor(np.array(action), dtype=torch.long).to(self.device)
        reward = torch.tensor(np.array(reward), dtype=torch.float32).to(self.device)
        done = np.array(done, dtype=bool)

        if len(state.shape) == 1:
            state = state.unsqueeze(0)
            next_state = next_state.unsqueeze(0)
            action = action.unsqueeze(0)
            reward = reward.unsqueeze(0)
            done = done.reshape(1)

        reward = reward / 10.0

        pred = self.model(state)

        target = pred.clone().detach()
        
        with torch.no_grad():
            next_q_values = self.target_model(next_state)
            max_next_q = torch.max(next_q_values, dim=1)[0]
        
        for idx in range(len(done)):
            if done[idx]:
                target[idx][action[idx]] = reward[idx]
            else:
                target[idx][action[idx]] = reward[idx] + self.gamma * max_next_q[idx]

        self.optimizer.zero_grad()
        loss = F.smooth_l1_loss(pred, target)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
        self.optimizer.step()