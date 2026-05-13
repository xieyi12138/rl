import gymnasium as gym


'''env=gym.make("FetchPush-v0")
o=env.observation_space
print(o)
a=env.action_space
print(a)'''
import gymnasium as gym

# 首先，确保您已经安装了 mujoco-py
# pip install mujoco-py

# 创建一个机械臂环境，例如 "FetchReach-v1"
env = gym.make('FetchReach-v1')

# 初始化环境
observation, info = env.reset()

# 运行环境
for _ in range(100):
    action = env.action_space.sample()  # 选择一个随机动作
    observation, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        observation, info = env.reset()
    env.render()  # 可视化环境
env.close()

