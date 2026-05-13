#这是学习技能的
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.distributions import Categorical
import gymnasium as gym
import matplotlib.pyplot as plt



class Actor(nn.Module):
    '''
    演员Actor网络
    '''
    def __init__(self, action_dim, state_dim, skill_dim):
        super(Actor, self).__init__()
        self.fc1 = nn.Linear(state_dim + skill_dim, 300)
        self.fc2 = nn.Linear(300, action_dim)
        self.ln = nn.LayerNorm(300)

    def forward(self, s, z):
        if isinstance(s, np.ndarray):
            s = torch.FloatTensor(s)
        if isinstance(z, np.ndarray):
            z = torch.FloatTensor(z)
        x = torch.cat([s, z], dim=-1)
        x = self.ln(F.relu(self.fc1(x)))
        out = F.softmax(self.fc2(x), dim=-1)
        return out


class Critic(nn.Module):
    '''
    评论家Critic网络
    '''
    def __init__(self, state_dim, skill_dim):
        super(Critic, self).__init__()
        self.fc1 = nn.Linear(state_dim + skill_dim, 300)
        self.fc2 = nn.Linear(300, 1)
        self.ln = nn.LayerNorm(300)

    def forward(self, s, z):
        if isinstance(s, np.ndarray):
            s = torch.FloatTensor(s)
        if isinstance(z, np.ndarray):
            z = torch.FloatTensor(z)
        x = torch.cat([s, z], dim=-1)
        x = self.ln(F.relu(self.fc1(x)))
        out = self.fc2(x)
        return out


class SkillDecoder(nn.Module):
    '''
    技能解码器，用于预测技能变量
    '''
    def __init__(self, state_dim, skill_dim):
        super(SkillDecoder, self).__init__()
        self.fc1 = nn.Linear(state_dim, 300)
        self.fc2 = nn.Linear(300, skill_dim)

    def forward(self, s):
        if isinstance(s, np.ndarray):
            s = torch.FloatTensor(s)
        x = F.relu(self.fc1(s))
        skill_pred = F.softmax(self.fc2(x), dim=-1)
        return skill_pred


class Actor_Critic:
    def __init__(self, env, skill_dim):
        self.gamma = 0.99
        self.lr_a = 3e-4
        self.lr_c = 5e-4
        self.lr_d = 3e-4
        self.beta = 0.01  # 互信息奖励的权重

        self.env = env
        self.action_dim = self.env.action_space.n
        self.state_dim = self.env.observation_space.shape[0]
        self.skill_dim = skill_dim

        self.actor = Actor(self.action_dim, self.state_dim, self.skill_dim)
        self.critic = Critic(self.state_dim, self.skill_dim)
        self.decoder = SkillDecoder(self.state_dim, self.skill_dim)

        self.actor_optim = torch.optim.Adam(self.actor.parameters(), lr=self.lr_a)
        self.critic_optim = torch.optim.Adam(self.critic.parameters(), lr=self.lr_c)
        self.decoder_optim = torch.optim.Adam(self.decoder.parameters(), lr=self.lr_d)

        self.loss = nn.MSELoss()

    def get_action(self, s, z):
        a = self.actor(s, z)
        dist = Categorical(a)
        action = dist.sample()
        log_prob = dist.log_prob(action)
        return action.detach().numpy(), log_prob

    def learn(self, log_prob, s, s_, z, rew):
        # 确保 z 是 PyTorch Tensor
        if isinstance(z, np.ndarray):
            z = torch.FloatTensor(z)

        # 使用 Critic 网络估计状态值
        v = self.critic(s, z)
        v_ = self.critic(s_, z)

        # Critic 更新
        critic_loss = self.loss(self.gamma * v_ + rew, v)
        self.critic_optim.zero_grad()
        critic_loss.backward()
        self.critic_optim.step()

        # 计算 TD 误差
        td = self.gamma * v_ + rew - v

        # Actor 更新
        loss_actor = -log_prob * td.detach()
        skill_pred = self.decoder(s)  # 不使用 detach
        diversity_loss = -torch.mean(torch.sum(z * torch.log(skill_pred + 1e-8), dim=-1))
        total_loss = loss_actor + self.beta * diversity_loss

        self.actor_optim.zero_grad()
        total_loss.backward()
        self.actor_optim.step()

        # Decoder 更新
        skill_pred = self.decoder(s)  # 重新计算 skill_pred
        decoder_loss = -torch.mean(torch.sum(z * torch.log(skill_pred + 1e-8), dim=-1))
        self.decoder_optim.zero_grad()
        decoder_loss.backward()
        self.decoder_optim.step()


# 环境初始化
env = gym.make('CartPole-v1')
skill_dim = 3  # 假设技能变量的维度为3
model = Actor_Critic(env, skill_dim)

reward = []
for episode in range(1000):
    s, _ = env.reset()
    s = np.array(s, dtype=np.float32)
    z = np.random.uniform(0, 1, skill_dim)  # 随机生成技能变量
    z /= np.sum(z)  # 归一化技能变量
    env.render()
    done = False
    ep_r = 0
    while not done:
        a, log_prob = model.get_action(s, z)
        s_, rew, done, _, _ = env.step(a)
        s_ = np.array(s_, dtype=np.float32)

        # 增加互信息奖励
        model.learn(log_prob, s, s_, z, rew)

        s = s_
        ep_r += rew
    reward.append(ep_r)
    print(f"Episode: {episode}, Reward: {ep_r}")

plt.plot(reward)
plt.xlabel("Episode")
plt.ylabel("Total Reward")
plt.title("Actor-Critic with Mutual Information")
plt.show()
