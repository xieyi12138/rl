'''import gymnasium as gym

RENDER = False
env = gym.make("CartPole-v1",render_mode="human")

print(env.action_space)
# print(env.get_action_meanings())

observation, info = env.reset(seed=42)
print(observation, info)


def action_pos(status):
    pos, v, ang, va = status
    # print(status)
    if pos <= 0:
        return 1
    else:
        return 0


def action_angle(status):
    pos, v, ang, va = status
    # print(status)
    if ang > 0:
        return 1
    else:
        return 0


steps = 0
for _ in range(10000):
    action = env.action_space.sample()
    observation, reward, terminated, truncated, info = env.step(action_angle(observation))
    print(observation, reward, terminated, truncated, info)

    if terminated or truncated:
        print("Episode finished after {} steps".format(steps))
        observation, info = env.reset()
        steps = 0
    else:
        steps += 1

env.close()

'''


'''
e = gym.make("LunarLander-v2")
obs = e.reset()
#e.render()
print(obs)
#observation,info
#(array([ 0.04508943, -0.00143347,  0.01393695, -0.02670612], dtype=float32), {})
print(e.action_space)
#Discrete(2)
print(e.observation_space)
#Box([-4.8000002e+00 -3.4028235e+38 -4.1887903e-01 -3.4028235e+38], [4.8000002e+00 3.4028235e+38 4.1887903e-01 3.4028235e+38], (4,), float32)
print(e.step(0))
#(array([ 0.00347889, -0.1992509 ,  0.04952484,  0.29999375], dtype=float32), 1.0, False, False, {})
#原来是observation, reward, done, info，而现在done变成了 terminated增加了truncated。
print(e.action_space.sample())
#0
print(e.observation_space.sample())
#[-4.66757447e-01 -1.64936819e+38  3.63493025e-01 -1.05736606e+37]

import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt


# 假设我们有一个列表用于y轴
y_data = [2, 3, 5, 7, 11]

# 使用range()函数生成x轴的索引
x_data = range(len(y_data))

# 创建一个新的图形和坐标轴（其实plt.plot()会自动创建一个新的图形和坐标轴，如果还没有的话）
# plt.figure()  # 这行代码通常可以省略，除非你需要设置特定的图形参数

# 绘制线图
plt.plot(x_data, y_data)

# 添加标题和轴标签
plt.title('My Plot')
plt.xlabel('Index')
plt.ylabel('Y Axis')

'''
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical
from torch.autograd import Variable
import numpy as np
import gymnasium as gym


probs = torch.tensor([0.5,0.5])
reward = 1.0
m = Categorical(probs)  # 创建一个伯努利分布，该分布的概率按照probs来
action = m.sample()
x = m.log_prob(action)
loss = -m.log_prob(action) * reward

