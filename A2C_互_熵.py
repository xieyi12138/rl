import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.distributions import Categorical
import gymnasium as gym


class Actor(nn.Module):
    '''
    演员Actor网络
    '''
    def __init__(self, action_dim, state_dim):
        super(Actor, self).__init__()
        self.fc1 = nn.Linear(state_dim, 300)
        self.fc2 = nn.Linear(300, action_dim)
        self.ln = nn.LayerNorm(300)

    def forward(self, s):
        if isinstance(s, np.ndarray):
            s = torch.FloatTensor(s)
        x = self.ln(F.relu(self.fc1(s)))
        out = F.softmax(self.fc2(x), dim=-1)
        return out


class Critic(nn.Module):
    '''
    评论家Critic网络
    '''
    def __init__(self, state_dim):
        super(Critic, self).__init__()
        self.fc1 = nn.Linear(state_dim, 300)
        self.fc2 = nn.Linear(300, 1)
        self.ln = nn.LayerNorm(300)

    def forward(self, s):
        if isinstance(s, np.ndarray):
            s = torch.FloatTensor(s)
        x = self.ln(F.relu(self.fc1(s)))
        out = self.fc2(x)
        return out


class Actor_Critic:
    def __init__(self, env):
        self.gamma = 0.99
        self.lr_a = 3e-4
        self.lr_c = 5e-4
        self.entropy_coef = 0.01  # 熵正则化系数

        self.env = env
        self.action_dim = self.env.action_space.n
        self.state_dim = self.env.observation_space.shape[0]

        self.actor = Actor(self.action_dim, self.state_dim)
        self.critic = Critic(self.state_dim)

        self.actor_optim = torch.optim.Adam(self.actor.parameters(), lr=self.lr_a)
        self.critic_optim = torch.optim.Adam(self.critic.parameters(), lr=self.lr_c)

        self.loss = nn.MSELoss()

    def get_action(self, s):
        a = self.actor(s)
        dist = Categorical(a)
        action = dist.sample()  # 可采取的action
        log_prob = dist.log_prob(action)  # 每种action的概率
        entropy = dist.entropy()  # 计算动作的熵
        return action.detach().numpy(), log_prob, entropy

    def learn(self, log_prob, entropy, s, s_, rew):
        # 使用Critic网络估计状态值
        v = self.critic(s)
        v_ = self.critic(s_)

        critic_loss = self.loss(self.gamma * v_ + rew, v)
        self.critic_optim.zero_grad()
        critic_loss.backward()
        self.critic_optim.step()

        td = self.gamma * v_ + rew - v  # 计算TD误差
        # Actor的损失函数包含策略梯度和熵正则化
        loss_actor = -log_prob * td.detach() - self.entropy_coef * entropy.mean() + self.entropy_coef * log_prob.mean()
        self.actor_optim.zero_grad()
        loss_actor.backward()
        self.actor_optim.step()


env = gym.make('CartPole-v1')
model = Actor_Critic(env)  # 实例化Actor_Critic算法类
reward = []
for episode in range(1000):
    s, _ = env.reset()  # 获取环境状态
    env.render()  # 界面可视化
    done = False  # 记录当前回合游戏是否结束
    ep_r = 0
    while not done:
        # 通过Actor_Critic算法对当前环境做出行动
        a, log_prob, entropy = model.get_action(s)

        # 获得在做出a行动后的最新环境
        s_, rew, done, _, _ = env.step(a)

        # 计算当前reward
        ep_r += rew

        # 训练模型
        model.learn(log_prob, entropy, s, s_, rew)

        # 更新环境
        s = s_
    reward.append(ep_r)
    print(f"episode:{episode} ep_r:{ep_r}")

