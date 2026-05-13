import gymnasium as gym
import torch
import torch.nn as nn
from lunar_agent import Agent


env = gym.make("LunarLander-v2",render_mode="human")
s,_=env.reset()
n_state = len(s)
n_action = env.action_space.n
agent = Agent(n_input=n_state,n_output=n_action)
PATH = "lunar_model.pt"
agent.test_net.load_state_dict(torch.load(PATH))

s_test, _ = env.reset()
while True:
    a = agent.test_net.act(s_test)
    s_next, r, done1, done2, info = env.step(a)

    if done1 or done2:
        env.reset()

    s_test = s_next