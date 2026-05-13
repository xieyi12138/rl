import gymnasium as gym
import numpy as np
import random
import torch
import torch.nn as nn
from lunar_agent import Agent


env = gym.make("LunarLander-v2")
s,_=env.reset()

EPISODE_DECAY=100000
EPISODE_START=1.0
EPISODE_END=0.02
TARGET_UPDATE_FREQUENCY = 10 


n_episode = 5000
n_time_step =1000

n_state = len(s)
n_action = env.action_space.n
agent = Agent(n_input=n_state,n_output=n_action)
REWARD_BUFFER = np.empty(shape = n_episode)

for episode_i in range(n_episode):
    episode_reward = 0
    for step_i in range(n_time_step):
        epsilon = np.interp(episode_i * n_time_step + step_i, [0, EPISODE_DECAY], [EPISODE_START, EPISODE_END])
        random_sample = random.random()

        if random_sample <= epsilon:
            a = env.action_space.sample()
        else:
            a = agent.Q_net.act(s)  #TODO

        s_next, r, done, _, info = env.step(a)
        agent.memo.add_memo(s, a, r, done, s_next)  # TODO
        s = s_next
        episode_reward += r

        if done:
            s,_= env.reset()
            REWARD_BUFFER[episode_i] = episode_reward
            break


        #if np.mean(REWARD_BUFFER[:episode_i]) >= 50:
            #print("训练完成，下面开始测试")
            #while True:
                #a = agent.Q_net.act(s)
                #s, r, done, _, info = env.step(a)
                #env.render()

                #if done:
                    #env.reset()


        if (episode_i >50) and (np.mean(REWARD_BUFFER[episode_i-20:episode_i]) >= -130):
            print("训练完成，下面开始测试")
            PATH = "lunar_model_1.pt"
            torch.save(agent.Q_net.state_dict(), PATH)
            env_test = gym.make("LunarLander-v2", render_mode="human")
            s_test, _ = env_test.reset()
            while True:
                a = agent.Q_net.act(s_test)
                s_next, r, done1, done2, info = env_test.step(a)

                if done1 or done2:
                    env_test.reset()
                s_test = s_next




        batch_s, batch_a, batch_r, batch_done, batch_s_next = agent.memo.sample()
        '''
        print("batch_s.shape:{}".format(batch_s.shape))
        print("batch_a.shape:{}".format(batch_a.shape))
        print("batch_r.shape:{}".format(batch_r.shape))
        print("batch_done:{}".format(batch_done.shape))
        '''

        '''batch_s.shape:torch.Size([64, 8])
        batch_a.shape:torch.Size([64, 1])
        batch_r.shape:torch.Size([64, 1])
        batch_done:torch.Size([64, 1])'''


        # 计算targets
        target_q_values = agent.target_net(batch_s_next)
        max_target_q_values = target_q_values.max(dim=1, keepdim=True)[0]
        targets = batch_r + agent.GAMMA * (1 - batch_done) * max_target_q_values  # (1-batch_done)是控制条件

        # 计算Q_values
        q_values = agent.Q_net(batch_s)
        a_q_values = torch.gather(input=q_values, dim=1, index=batch_a)

        # 计算loss值
        loss = nn.functional.smooth_l1_loss(targets, a_q_values)

        # 梯度下降，反向传播
        agent.optimizer.zero_grad()
        loss.backward()
        agent.optimizer.step()

        # C次之后进行同步
    if episode_i % TARGET_UPDATE_FREQUENCY == 0:
        agent.target_net.load_state_dict(agent.Q_net.state_dict())

        # 显示奖励值
        print("Episode:{}".format(episode_i))
        print("TOTAL_AVG.Reward:{}".format(np.mean(REWARD_BUFFER[:episode_i])))
        print("RECENT10_AVG.Reward:{}".format(np.mean(REWARD_BUFFER[episode_i-10:episode_i])))


