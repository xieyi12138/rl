import gymnasium as gym
import numpy as np

ENV_NAME = "LunarLander-v2"
GAMMA = 0.9
ALPHA = 0.2
TEST_EPISODES = 10

def LS(state_array):
    a = int((state_array[0] + 1.5) / 0.3)
    b = int((state_array[1] + 1.5) / 0.3)

    c = int((state_array[2] + 5) )
    d = int((state_array[2] + 5) )

    e = int((state_array[4]+3.1415927 )/0.1)
    f = int((state_array[5] + 5))

    g = int((state_array[6]))
    h = int((state_array[7]))
    return a,b,c,d,e,f,g,h

class Agent:

    def __init__(self):

        self.env = gym.make(ENV_NAME)
        self.state,_= self.env.reset()
        self.values = np.zeros([15, 15, 15, 15, 100, 15, 2, 2, self.env.action_space.n])
        #self.values = np.zeros([30,30,100,100,360,100,2,2, self.env.action_space.n])

    def sample_env(self):
        action = self.env.action_space.sample()
        old_state = self.state
        new_state, reward, is_done, _, __ = self.env.step(action)
        if is_done:
            self.state, _ = self.env.reset()
        else:
            self.state = new_state
        return (old_state, action, reward, new_state)

    def best_value_and_action(self, state):
        best_value, best_action = None, None
        a, b, c, d, e, f,g,h=LS(state)
        for action in range(self.env.action_space.n):
            action_value = self.values[a,b,c,d,e,f,g,h, action]
            if best_value is None or best_value < action_value:
                best_value = action_value
                best_action = action
        return best_value, best_action

    def value_update(self, s, action, r, next_s):
        a, b, c, d, e, f, g, h = LS(s)
        best_v, _ = self.best_value_and_action(next_s)
        new_val = r + GAMMA * best_v
        old_val = self.values[a, b, c, d, e, f, g, h,action]
        self.values[a, b, c, d, e, f, g, h,action] = old_val * (1-ALPHA) + new_val * ALPHA

    def play_episode(self, env):
        total_reward = 0.0
        state,_ = env.reset()
        while True:
            random_number= np.random.uniform(0, 1)
            if random_number <0.1:
                action = env.action_space.sample()
            else:
                _, action = self.best_value_and_action(state)
            new_state, reward, is_done, _, __ = env.step(action)
            total_reward += reward
            if is_done:
                break
            state = new_state
        return total_reward

if __name__ == "__main__":
    test_env = gym.make(ENV_NAME)
    agent = Agent()
    #print(agent.values[0,0,0,0,0,0])

    iter_no = 0
    best_reward = -10000
    while True:
        iter_no += 1
        s, a, r, next_s = agent.sample_env()
        agent.value_update(s, a, r, next_s)
        print("正在更新Q表")
        reward = 0.0
        for i in range(TEST_EPISODES):
            print(1)
            reward = reward + agent.play_episode(test_env)
            print("2")
        reward = reward / TEST_EPISODES
        # writer.add_scalar("reward", reward, iter_no)
        if reward > best_reward:
            print("Best reward updated %.3f -> %.3f" % (best_reward, reward))
            best_reward = reward
        if reward > 200:
            print("Solved in %d iterations!" % iter_no)
            break
    #print(agent.values)




    """print(agent.state)
    #(array([ 0.00599337,  1.4032995 ,  0.6070447 , -0.33870718, -0.00693799, -0.13750458,  0.        ,  0.        ], dtype=float32), {})
    print(agent.env.action_space)
    #Discrete(4)
    print(agent.env.observation_space)
    #Box([-1.5       -1.5       -5.        -5.        -3.1415927 -5.
 -0.        -0.       ], [1.5       1.5       5.        5.        3.1415927 5.        1.
 1.       ], (8,), float32)
    print(agent.env.step(0))
    (array([-1.3142586e-03,  1.3891474e+00, -6.6477351e-02, -4.9665737e-01,
        1.5130879e-03,  1.4900671e-02,  0.0000000e+00,  0.0000000e+00],
      dtype=float32), -1.4948588623486216, False, False, {})
    print(agent.env.action_space.sample())
    #3
    """
    #print(agent.state)
    #print(array)
    #print(array[0])