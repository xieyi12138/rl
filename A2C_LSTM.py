import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
import gymnasium as gym

torch.autograd.set_detect_anomaly(True)

class ActorCriticLSTM(nn.Module):
    def __init__(self, state_dim, action_dim, lstm_hidden_size=64, hidden_dim=32):
        super(ActorCriticLSTM, self).__init__()

        # LSTM层
        self.lstm = nn.LSTM(state_dim, lstm_hidden_size, batch_first=True)

        # Actor网络
        self.actor_fc = nn.Linear(lstm_hidden_size, hidden_dim)
        self.acts_prob = nn.Linear(hidden_dim, action_dim)

        # Critic网络
        self.critic_fc = nn.Linear(lstm_hidden_size, hidden_dim)
        self.value = nn.Linear(hidden_dim, 1)

    def forward(self, s, hidden_state):
        # LSTM层
        s = s.unsqueeze(0).unsqueeze(0)  # 添加 batch 和时间步维度
        lstm_out, hidden_state = self.lstm(s, hidden_state)
        lstm_out = lstm_out[:, -1, :]  # 取出最后时间步的输出

        # Actor网络
        actor_out = torch.tanh(self.actor_fc(lstm_out))
        acts_prob = torch.softmax(self.acts_prob(actor_out), dim=-1)

        # Critic网络
        critic_out = torch.tanh(self.critic_fc(lstm_out))
        value = self.value(critic_out)

        return acts_prob, value, hidden_state

    def init_hidden_state(self):
        return (torch.zeros(1, 1, 64), torch.zeros(1, 1, 64))  # 初始化隐藏状态


class A2C:
    def __init__(self, state_dim, action_dim, lr=0.001, gamma=0.99):
        self.actor_critic = ActorCriticLSTM(state_dim, action_dim)
        self.optimizer = optim.Adam(self.actor_critic.parameters(), lr=lr)
        self.gamma = gamma  # 折扣因子

    def choose_action(self, s, hidden_state):
        s = torch.FloatTensor(s)
        acts_prob, _, hidden_state = self.actor_critic(s, (hidden_state[0].detach(), hidden_state[1].detach()))
        dist = Categorical(acts_prob)
        action = dist.sample()
        return action.item(), hidden_state, dist.log_prob(action)

    def learn(self, states, td_targets, log_probs):
        # Critic损失
        values = []
        for s, hidden_state in states:
            hidden_state = (hidden_state[0].detach(), hidden_state[1].detach())
            _, value, _ = self.actor_critic(torch.FloatTensor(s), hidden_state)
            values.append(value)
        values = torch.cat(values).squeeze()
        td_targets = torch.FloatTensor(td_targets)

        # Critic 和 Actor 的损失计算
        critic_loss = (td_targets - values).pow(2).mean()

        # Actor损失
        log_probs = torch.stack(log_probs)
        advantages = td_targets - values.detach()
        actor_loss = -(log_probs * advantages).mean()

        total_loss = actor_loss + critic_loss

        # 优化步骤
        self.optimizer.zero_grad()
        total_loss.backward()
        self.optimizer.step()


# 主训练代码
env = gym.make('CartPole-v1')
state_dim = env.observation_space.shape[0]
action_dim = env.action_space.n

model = A2C(state_dim, action_dim)

for episode in range(200):
    s, _ = env.reset()
    hidden_state = model.actor_critic.init_hidden_state()
    done = False
    states, rewards, log_probs = [], [], []
    episode_reward = 0
    while not done:
        a, hidden_state, log_prob = model.choose_action(s, hidden_state)

        s_, reward, done, _, _ = env.step(a)

        states.append((s, (hidden_state[0].detach(), hidden_state[1].detach())))
        rewards.append(reward)
        log_probs.append(log_prob)

        s = s_
        episode_reward += reward

    # 计算 TD 目标
    td_targets = []
    g = 0
    for r in reversed(rewards):
        g = r + model.gamma * g  # 使用 model.gamma 计算TD目标
        td_targets.insert(0, g)

    # 学习更新
    model.learn(states, td_targets, log_probs)

    print(f"Episode {episode}: Total Reward = {episode_reward}")
