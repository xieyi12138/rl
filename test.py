import gymnasium as gym
import numpy as np
import dill
import torch
from Q_learning import QLearning
from sarsa import sarsa

import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt

agent = QLearning()
agent.Q_table = torch.load('Q_model.pkl',pickle_module=dill)

agent1 = sarsa()
agent1.sarsa_table = torch.load('sarsa_model.pkl',pickle_module=dill)

'''
env = gym.make("CliffWalking-v0",render_mode="human")
rewards = []
s_test, _ = env.reset()
for i_ep in range(100): # 训练的最大100次
    ep_reward = 0  # 记录每个episode的reward
    state, _ = env.reset()  # 重置环境, 重新开一局（即开始新的一个episode）
    while True:
        action = np.argmax(agent.Q_table[state])  # 贪心最大化动作
        next_state, reward, done, _, _ = env.step(action)  # 与环境进行一次动作交互
        state = next_state  # 存储上一个观察值
        ep_reward += reward
        if done:
            break
    rewards.append(ep_reward)
    print("Episode:{}/{}: reward:{:.1f}".format(i_ep+1, agent.train_eps,ep_reward))
'''

# 创建折线图
plt.plot(agent.Q_table, label='Q learning')
plt.plot(agent1.sarsa_table, label='sarsa', linestyle='--')

# 添加标题和标签
plt.title('Comparison of Q learning and sarsa')
plt.xlabel('episodes')
plt.ylabel('rewards')
# 显示图形
plt.show()

