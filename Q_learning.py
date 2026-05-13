import gymnasium as gym
import numpy as np
import math
import dill
import torch

import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt


env = gym.make("CliffWalking-v0")  # 0 up, 1 right, 2 down, 3 left
#obs = env.reset()
#print(obs)  (36, {'prob': 1})
#print(env.action_space) Discrete(4)
#print(env.observation_space) print(e.observation_space)
#print(env.action_space.sample()) 3
#print(env.step(3))
#(36, -1, False, False, {'prob': 1.0})
#observation, reward, done, info这是原来的元组
#observation, reward, terminated, truncated, info这是现在的元组

#定义一个智能体的类
class QLearning:
    def __init__(self):
        self.n_actions = env.action_space.n
        self.lr = 0.1 #学习率
        self.gamma = 0.9 #折扣因子
        # ε-贪心策略中的初始epsilon，减小此值可减少学习开始时的随机探索几率
        self.epsilon_start = 0.95
        # ε-贪心策略中的终止epsilon，越小学习结果越逼近
        self.epsilon_end = 0.01
        # e-greedy策略中epsilon的衰减率，此值越大衰减的速度越快
        self.epsilon_decay = 300
        # 最大训练episode数
        self.train_eps = 400
        # 初始话采样数
        self.sample_count = 0
        # 初始化Q-table
        self.Q_table = np.zeros([env.observation_space.n, env.action_space.n])


    #选择动作函数
    def choose_action(self, state):
        self.sample_count += 1
        self.epsilon = self.epsilon_end + (self.epsilon_start - self.epsilon_end) * \
                       math.exp(-1. * self.sample_count / self.epsilon_decay)  # epsilon是会递减的，这里选择指数递减
        # e-greedy 策略
        if np.random.uniform(0, 1) > self.epsilon:
            action = np.argmax(self.Q_table[state])  # 选择Q(s,a)最大对应的动作
        else:
            action = np.random.choice(self.n_actions)  # 随机选择动作
        return action

    def update(self, state, action, reward, next_state, done):
        Q_predict = self.Q_table[state][action]  # 读取预测价值
        if done:  # 终止状态判断
            Q_target = reward  # 终止状态下获取不到下一个动作，直接将 Q_target 更新为对应的奖励
        else:
            Q_target = reward + self.gamma * np.max(self.Q_table[next_state])
        self.Q_table[state][action] += self.lr * (Q_target - Q_predict)


#以下是训练过程
agent = QLearning()
rewards = []
#下面这个奖励值是为了能够看清奖励的变化趋势
ma_rewards = [] # moving average reward
for i_ep in range(agent.train_eps): # train_eps: 训练的最大episodes数
    ep_reward = 0  # 记录每个episode的reward
    state, _ = env.reset()  # 重置环境, 重新开一局（即开始新的一个episode）
    while True:
        action = agent.choose_action(state)  # 根据算法选择一个动作
        next_state, reward, done, _, _ = env.step(action)  # 与环境进行一次动作交互
        agent.update(state, action, reward, next_state, done)  # Q-learning算法更新
        state = next_state  # 存储上一个观察值
        ep_reward += reward
        if done:
            break
    rewards.append(ep_reward)
    if ma_rewards:
        ma_rewards.append(ma_rewards[-1]*0.9+ep_reward*0.1)
    else:
        ma_rewards.append(ep_reward)
    print("Episode:{}/{}: reward:{:.1f}".format(i_ep+1, agent.train_eps,ep_reward))


plt.plot(rewards)
# 添加标题和标签
plt.title('rewards of Q-learning')
plt.xlabel('episodes')
plt.ylabel('rewards')
# 显示图形
plt.show()

#保存模型
torch.save(
    obj=agent.Q_table,
    f="Q_model.pkl",
    pickle_module=dill)



