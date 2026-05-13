import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical
from torch.autograd import Variable
import numpy as np
import gymnasium as gym

class PGNet(nn.Module):
    def __init__(self,input_dim,output_dim,hidden_dim=128):
        """ 初始化q网络，为全连接网络
            input_dim: 输入的特征数即环境的状态维度
            output_dim: 输出的动作维度
        """
        super(PGNet,self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)  # 输入层
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)  # 隐藏层
        self.fc3 = nn.Linear(hidden_dim, output_dim)  # 输出层

    def forward(self,x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = torch.sigmoid(self.fc3(x))
        return x


class PolicyGradient:

    def __init__(self, model):
        self.gamma = 0.99
        self.device = torch.device('cpu')
        self.policy_net = model.to(self.device)
        self.state_pool, self.action_pool, self.reward_pool = [], [], []
        self.optimizer = torch.optim.RMSprop(self.policy_net.parameters(), lr=0.02)

    def sample_action(self, state):
        # 将状态转换为PyTorch张量，并确保其数据类型为浮点数
        state = torch.from_numpy(state).float()
        # 将张量转换为Variable对象，这允许我们使用autograd来计算梯度
        state = Variable(state)
        # 利用策略网络计算给定状态的概率分布
        probs = self.policy_net(state)
        # 创建一个伯努利分布，该分布的概率参数来自策略网络的输出
        m = Categorical(probs)
        # 从伯努利分布中采样一个动作，这会返回一个二进制动作（0或1）
        action = m.sample()
        # 将采样得到的动作张量转换为NumPy数组，并将其转换为整数类型
        action = action.data.numpy().astype(int)
        # 返回采样到的动作（整数）
        return action

    def predict_action(self, state):
        # 与sample_action类似，将状态转换为PyTorch张量，并确保其数据类型为浮点数
        state = torch.from_numpy(state).float()
        # 将张量转换为Variable对象
        state = Variable(state)
        # 计算给定状态的概率分布
        probs = self.policy_net(state)
        # 创建一个伯努利分布，该分布的概率参数来自策略网络的输出
        m = Categorical(probs)
        # 从伯努利分布中采样一个动作
        action = torch.argmax(probs)
        # 将采样得到的动作张量转换为NumPy数组，并将其转换为整数类型
        action = action.data.numpy().astype(int)
        # 返回采样到的动作（整数）
        return action


    def store(self, s, a, r):
        self.state_pool.append(s)
        self.action_pool.append(a)
        self.reward_pool.append(r)

    def update(self):
        state_pool, action_pool, reward_pool = self.state_pool, self.action_pool, self.reward_pool
        # 计算折扣回报（Discount reward）
        running_add = 0
        for i in reversed(range(len(reward_pool))):
            if reward_pool[i] == 0:
                running_add = 0  # 如果当前奖励为0，则重新开始计算
            else:
                running_add = running_add * self.gamma + reward_pool[i]  # 利用指数衰减计算未来奖励
            reward_pool[i] = running_add  # 更新存储的奖励值

        # 计算奖励的平均值和标准差，并归一化奖励
        reward_mean = np.mean(reward_pool)
        reward_std = np.std(reward_pool)
        for i in range(len(reward_pool)):
            reward_pool[i] = (reward_pool[i] - reward_mean) / reward_std  # 归一化奖励

        # 清空梯度
        self.optimizer.zero_grad()

        # 遍历每一个状态-动作对，计算损失函数并反向传播
        for i in range(len(reward_pool)):
            state = state_pool[i]
            action = torch.tensor(action_pool[i])  # 将动作转换为张量
            reward = reward_pool[i]
            state = torch.from_numpy(state).float() # 将状态转换为张量
            probs = self.policy_net(state)  # 计算状态下的动作概率
            m = Categorical(probs)
            loss = -m.log_prob(action) * reward  # 计算损失，负得分函数乘以奖励
            loss.backward()  # 执行梯度下降

        # 更新网络参数
        self.optimizer.step()

        # 清空记忆库中的数据
        self.state_pool, self.action_pool, self.reward_pool = [], [], []



RENDER = False
DISPLAY_REWARD_THRESHOLD = 400
env = gym.make("CartPole-v1",render_mode="human")
pg_module = PGNet(
    input_dim = env.observation_space.shape[0],
    output_dim = env.action_space.n,
)
RL = PolicyGradient(pg_module)

for i_episode in range(3000):

    state,_ = env.reset()

    while True:
        if RENDER:
            env.render()
        action = RL.sample_action(state)
        next_state, reward, done, _, _ = env.step(action)
        RL.store(state, action, reward)

        if done:
            ep_rs_sum = sum(RL.reward_pool)

            if 'running_reward' not in globals():
                running_reward = ep_rs_sum
            else:
                running_reward = running_reward * 0.99 + ep_rs_sum * 0.01

            if running_reward > DISPLAY_REWARD_THRESHOLD:
                RENDER = True  # rendering
            print("episode:", i_episode, "  reward:", int(ep_rs_sum))

            RL.update()
            break
        state = next_state
