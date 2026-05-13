import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.distributions import Categorical
import matplotlib.pyplot as plt
import gymnasium as gym


class NoisyLinear(nn.Module):
    def __init__(self, in_features, out_features, sigma_init=0.001):
        super(NoisyLinear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features

        # 初始化权重参数 (μ)
        self.weight_mu = nn.Parameter(torch.FloatTensor(out_features, in_features).uniform_(-0.1, 0.1))
        self.bias_mu = nn.Parameter(torch.FloatTensor(out_features).uniform_(-0.1, 0.1))

        # 初始化噪声参数 (σ)
        self.weight_sigma = nn.Parameter(torch.FloatTensor(out_features, in_features).fill_(sigma_init))
        self.bias_sigma = nn.Parameter(torch.FloatTensor(out_features).fill_(sigma_init))

        # 用于存储噪声
        self.register_buffer("weight_epsilon", torch.FloatTensor(out_features, in_features))
        self.register_buffer("bias_epsilon", torch.FloatTensor(out_features))

    def forward(self, x):
        # 生成噪声
        self.weight_epsilon.normal_()
        self.bias_epsilon.normal_()

        # 添加噪声到权重和偏置
        weight = self.weight_mu + self.weight_sigma * self.weight_epsilon
        bias = self.bias_mu + self.bias_sigma * self.bias_epsilon

        return F.linear(x, weight, bias)

class Actor(nn.Module):
    '''
    演员Actor网络
    '''
    def __init__(self, action_dim, state_dim):
        super(Actor, self).__init__()
        self.fc1 = nn.Linear(state_dim, 300)
        self.fc2 = NoisyLinear(300, action_dim)
        self.ln = nn.LayerNorm(300)

    def forward(self, s):
        if isinstance(s, np.ndarray):
            s = torch.FloatTensor(s)
        x = self.ln(F.relu(self.fc1(s)))
        out = F.softmax(self.fc2(x), dim=-1)
        #输入维度为action_dim，输出维度也为action_dim，但每个元素都被转换为一个概率值。
        return out

class Actor_old(nn.Module):
    '''
    演员Actor网络
    '''
    def __init__(self, action_dim, state_dim):
        super(Actor_old, self).__init__()
        self.fc1 = nn.Linear(state_dim, 300)
        self.fc2 = nn.Linear(300, action_dim)
        self.ln = nn.LayerNorm(300)

    def forward(self, s):
        if isinstance(s, np.ndarray):
            s = torch.FloatTensor(s)
        x = self.ln(F.relu(self.fc1(s)))
        out = F.softmax(self.fc2(x), dim=-1)
        #输入维度为action_dim，输出维度也为action_dim，但每个元素都被转换为一个概率值。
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
        #这个out是一个标量值，代表价值
        return out


class Actor_Critic:
    def __init__(self, env):
        self.gamma = 0.99
        self.lr_a = 3e-4
        self.lr_c = 5e-4
        self.beta = 0.001

        self.env = env
        self.action_dim = self.env.action_space.n             #获取描述行动的数据维度
        self.state_dim = self.env.observation_space.shape[0]  #获取描述环境的数据维度

        self.actor = Actor(self.action_dim, self.state_dim)   #创建演员网络
        self.actor_old = Actor_old(self.action_dim, self.state_dim)
        self.critic = Critic(self.state_dim)                  #创建评论家网络

        self.actor_optim = torch.optim.Adam(self.actor.parameters(), lr=self.lr_a)
        self.critic_optim = torch.optim.Adam(self.critic.parameters(), lr=self.lr_c)

        self.loss = nn.MSELoss()
        self.copy()

    def copy(self):
        # 将 fc1 和 ln 层的参数直接复制，因为它们是兼容的
        self.actor_old.fc1.load_state_dict(self.actor.fc1.state_dict())
        self.actor_old.ln.load_state_dict(self.actor.ln.state_dict())

        # 手动复制 NoisyLinear 的核心权重和偏置
        self.actor_old.fc2.weight.data.copy_(self.actor.fc2.weight_mu.data)
        self.actor_old.fc2.bias.data.copy_(self.actor.fc2.bias_mu.data)

    def get_action(self, s):
        with torch.no_grad():
            a_n = self.actor_old(s)
            dist_n = Categorical(a_n)
            #action_n = dist_n.sample()             #可采取的action
            #log_prob_n = dist_n.log_prob(action_n)

        a = self.actor(s)
        dist = Categorical(a)
        action = dist.sample()             #可采取的action
        log_prob = dist.log_prob(action)   #每种action的概率
        kl_divergence = torch.clamp(torch.distributions.kl.kl_divergence(dist, dist_n).mean(), min=0.0)

        return action.detach().numpy(), log_prob, kl_divergence

    def learn(self, log_prob, s, s_, rew, kl_divergence):
        #使用Critic网络估计状态值
        v = self.critic(s)
        v_ = self.critic(s_)

        critic_loss = self.loss(self.gamma * v_ + rew, v)
        self.critic_optim.zero_grad()
        critic_loss.backward()
        self.critic_optim.step()

        td = self.gamma * v_ + rew - v          #计算TD误差
        loss_actor = -log_prob * td.detach() + self.beta * kl_divergence
        #print(f"1: {log_prob * td.detach()}, 2: {kl_divergence}")
        self.actor_optim.zero_grad()
        loss_actor.backward()
        self.actor_optim.step()




env = gym.make('CartPole-v1')
model = Actor_Critic(env)  #实例化Actor_Critic算法类
reward = []
for episode in range(200):
    s,_ = env.reset()  #获取环境状态
    env.render()     #界面可视化
    done = False     #记录当前回合游戏是否结束
    ep_r = 0
    while not done:
        # 通过Actor_Critic算法对当前环境做出行动
        a,log_prob,kl_divergence = model.get_action(s)

        # 获得在做出a行动后的最新环境
        s_,rew,done,_,_  = env.step(a)

        #计算当前reward
        ep_r += rew

        #训练模型
        model.learn(log_prob,s,s_,rew,kl_divergence)

        #更新环境
        s = s_
    reward.append(ep_r)
    print(f"episode:{episode} ep_r:{ep_r}")
    #plt.plot(reward)
#plt.show()


