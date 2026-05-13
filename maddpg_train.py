from pettingzoo.mpe import simple_adversary_v3
import collections
import torch
import random
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os
import time
from maddpg_agent import Agent

#set device
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"Using device:{device}")

#将观测转化为全局的state
def multi_obs_to_state(multi_obs):
    state = np.array([])
    for agent_obs in multi_obs.values():
        state = np.concatenate([state,agent_obs])
    return state

NUM_EPISODE = 10000
NUM_STEP = 200
MEMORY_SIZE = 100000
BATCH_SIZE = 512
TARGET_UPDATE_INTERVAL = 200
LR_ACTOR = 0.01
LR_CRITIC = 0.01
HIDDEN_DIM = 64
GAMMA = 0.99
TAU = 0.01

#initialize the agents
env = simple_adversary_v3.parallel_env(N=2, max_cycles=NUM_STEP, continuous_actions=True)
multi_obs, infos = env.reset()
NUM_AGENT = env.num_agents
agent_name_list = env.agents
scenario = "simple_adversary_v3"
current_path = os.path.dirname(os.path.realpath(__file__))
agent_path = current_path + "/models/" + scenario + '/'
timestamp = time.strftime("%Y%m%d%H%M%S")

#obs_dim
obs_dim = []
for agent_obs in multi_obs.values():
    obs_dim.append(agent_obs.shape[0])
state_dim = sum(obs_dim)
#action_dim
action_dim = []
for agent_name in agent_name_list:
    action_dim.append(env.action_space(agent_name).sample().shape[0])


agents = []
for agent_i in range(NUM_AGENT):
    agent = Agent(memo_size=MEMORY_SIZE, obs_dim=obs_dim[agent_i], state_dim=state_dim, n_agent=NUM_AGENT, action_dim=action_dim[agent_i],
                 alpha=LR_ACTOR, beta=LR_CRITIC, fc1_dims=HIDDEN_DIM, fc2_dims=HIDDEN_DIM, gamma=GAMMA, tau=TAU, batch_size=BATCH_SIZE)  #TODO
    agents.append(agent)


#main training loop
for episode_i in range(NUM_EPISODE):
    multi_obs, infos = env.reset()
    episode_reward = 0
    multi_done = {agent_name: False for agent_name in agent_name_list}

    for step_i in range(NUM_STEP):
        total_step = episode_i * NUM_STEP + step_i
        #收集所有agent的动作
        multi_actions = {}
        for agent_i,agent_name in enumerate(agent_name_list):
            agent = agents[agent_i]
            single_obs = multi_obs[agent_name]
            single_action = agent.get_action(single_obs)
            multi_actions[agent_name] = single_action
        #执行动作
        multi_next_obs, multi_reward, multi_done, multi_truncations, infos = env.step(multi_actions)
        state = multi_obs_to_state(multi_obs)
        next_state = multi_obs_to_state(multi_next_obs)

        if step_i >= NUM_STEP - 1:
            multi_done = {agent_name: True for agent_name in agent_name_list}

        #store memory(每个agent有自己的buffer)
        for agent_i, agent_name in enumerate(agent_name_list):
            agent = agents[agent_i]
            single_obs = multi_obs[agent_name]
            single_next_obs = multi_next_obs[agent_name]
            single_action = multi_actions[agent_name]
            single_reward = multi_reward[agent_name]
            single_done = multi_done[agent_name]
            agent.replay_buffer.add_memo(single_obs,single_next_obs,state,next_state,single_action,single_reward,single_done)

        #update
        #开辟一段空间
        multi_batch_obses = []
        multi_batch_next_obses = []
        multi_batch_states = []
        multi_batch_next_states = []
        multi_batch_actions = []
        multi_batch_next_actions = []
        multi_batch_online_actions = []
        multi_batch_rewards = []
        multi_batch_dones = []

        #sample
        current_memo_size = min(MEMORY_SIZE, total_step+1)
        if current_memo_size < BATCH_SIZE:
            batch_idx = range(0,current_memo_size)
        else:
            batch_idx = np.random.choice(current_memo_size, BATCH_SIZE)

        for agent_i in range(NUM_AGENT):
            agent = agents[agent_i]
            batch_obses,batch_next_obses,batch_states,batch_next_states,batch_actions\
                ,batch_rewards,batch_dones = agent.replay_buffer.sample(batch_idx)

            batch_obses_tensor = torch.tensor(batch_obses, dtypr=torch.float).to(device)
            batch_next_obses_tensor = torch.tensor(batch_next_obses, dtypr=torch.float).to(device)
            batch_states_tensor = torch.tensor(batch_states, dtypr=torch.float).to(device)
            batch_next_states_tensor = torch.tensor(batch_next_states, dtypr=torch.float).to(device)
            batch_actions_tensor = torch.tensor(batch_actions, dtypr=torch.float).to(device)
            batch_rewards_tensor = torch.tensor(batch_rewards, dtypr=torch.float).to(device)
            batch_dones_tensor = torch.tensor(batch_dones, dtypr=torch.float).to(device)

            multi_batch_obses.append(batch_obses_tensor)
            multi_batch_next_obses.append(batch_next_obses_tensor)
            multi_batch_states.append(batch_states_tensor)
            multi_batch_next_states.append(batch_next_states_tensor)
            multi_batch_actions.append(batch_actions_tensor)

            single_batch_next_actions = agent.target_actor.forward(batch_next_obses_tensor)
            multi_batch_next_actions.append(single_batch_next_actions)

            single_batch_online_actions = agent.actor.forward(batch_obses_tensor)
            multi_batch_online_actions.append(single_batch_online_actions)

            multi_batch_rewards.append(batch_rewards_tensor)
            multi_batch_dones.append(batch_dones_tensor)

        multi_batch_actions_tensor = torch.cat(multi_batch_actions, dim=1).to(device)
        multi_batch_next_actions_tensor = torch.cat(multi_batch_next_actions, dim=1).to(device)
        multi_batch_online_actions_tensor = torch.cat(multi_batch_online_actions, dim=1).to(device)

        #update critic and actor
        if (total_step + 1) % TARGET_UPDATE_INTERVAL == 0:
            for agent_i in range(NUM_AGENT):
                agent = agents[agent_i]

                batch_obses_tensor = multi_batch_obses[agent_i]
                batch_states_tensor = multi_batch_states[agent_i]
                batch_next_states_tensor = multi_batch_next_states[agent_i]
                batch_rewards_tensor = batch_rewards[agent_i]
                batch_dones_tensor = batch_dones[agent_i]
                batch_actions_tensor = batch_actions[agent_i]

                #target critic
                critic_target_q = agent.target_critic.forward(batch_next_states_tensor,multi_batch_next_actions_tensor.detach())
                y = (batch_rewards_tensor + (1 - batch_dones_tensor) * agent.gamma * critic_target_q).flatten()
                critic_q = agent.critic.forward(batch_states_tensor,multi_batch_actions_tensor.detach()).flatten
                critic_loss = nn.MSELoss()(y,critic_q)
                agent.critic.optimizer.zero_grad()
                critic_loss.backward()
                agent.critic.optimizer.step()

                actor_loss = agent.critic.forward(batch_states_tensor,multi_batch_online_actions_tensor.detach()).flatten()
                actor_loss = -torch.mean(actor_loss)
                agent.actor.optimizer.zero_grad()
                actor_loss.backward()
                agent.actor.optimizer.step()

                #update target critic and actor
                for target_param, param, in zip(agent.target_critic.parameters(), agent.critic.parameters()):
                    target_param.data.copy_(agent.tau * param.data + (1.0 - agent.tau) * target_param.data)

                for target_param, param, in zip(agent.target_actor.parameters(), agent.actor.parameters()):
                    target_param.data.copy_(agent.tau * param.data + (1.0 - agent.tau) * target_param.data)

        multi_obs = multi_next_obs
        episode_reward += sum([single_reward for single_reward in multi_reward.values()])
        print(f"Episode reward: {episode_reward}")

        #Render the env
        if (episode_i + 1) % 200 ==0:
            env = simple_adversary_v3.parallel_env(N=2, max_cycles=NUM_STEP,
                                                   continuous_actions=True, render_mode="human")
            for test_ep_i in range(10):
                multi_obs, infos = env.reset()
                for step_i in range(NUM_STEP):
                    multi_actions = {}
                    for agent_i, agent_name in enumerate(agent_name_list):
                        agent = agents[agent_i]
                        single_obs = multi_obs[agent_name]
                        single_action = agent.get_action(single_obs)
                        multi_actions[agent_name] = single_action
                    multi_next_obs, multi_reward, multi_done, multi_truncations, infos = env.step(multi_actions)
                    multi_obs = multi_next_obs


        #保持模型





env.close()