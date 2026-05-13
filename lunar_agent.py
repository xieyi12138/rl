import numpy as np
import random
import torch
import torch.nn as nn



class Replaymemory:
    def __init__(self,n_s,n_a):
        self.n_s = n_s
        self.n_a = n_a
        self.MEMORY_SIZE = 1000
        self.BATCH_SIZE = 64  # 一次取多少个数
        self.all_s = np.empty(shape=(self.MEMORY_SIZE, self.n_s), dtype=np.float32)
        self.all_a = np.random.randint(low=0, high=n_a, size=self.MEMORY_SIZE, dtype=np.uint8)
        self.all_r = np.empty(self.MEMORY_SIZE, dtype=np.float32)
        self.all_done = np.random.randint(low=0, high=2, size=self.MEMORY_SIZE, dtype=np.uint8)
        self.all_s_next = np.empty(shape=(self.MEMORY_SIZE, self.n_s), dtype=np.float32)
        self.t_memo = 0
        self.t_max = 0

    def add_memo(self,s,a,r,done,s_next):
        self.all_s[self.t_memo] = s
        self.all_a[self.t_memo] = a
        self.all_r[self.t_memo] = r
        self.all_done[self.t_memo] = done
        self.all_s_next[self.t_memo] = s_next
        #判断当中是否有64个
        self.t_max = max(self.t_max,self.t_memo+1)
        self.t_memo = (self.t_memo + 1)%self.MEMORY_SIZE

    def sample(self):  # 一次抽取64个

        if self.t_max >= self.BATCH_SIZE:
            idexs = random.sample(range(0, self.t_max), self.BATCH_SIZE)
        else:
            idexs = range(0, self.t_max)

        batch_s = []
        batch_a = []
        batch_r = []
        batch_done = []
        batch_s_next = []

        for idx in idexs:
            batch_s.append(self.all_s[idx])
            batch_a.append(self.all_a[idx])
            batch_r.append(self.all_r[idx])
            batch_done.append(self.all_done[idx])
            batch_s_next.append(self.all_s_next[idx])

        batch_a_tensor = torch.as_tensor(np.asarray(batch_a), dtype=torch.int64)
        #print("numpy_a_tensor:{}".format(batch_a_tensor.shape)) #numpy_a_tensor:torch.Size([64])
        batch_s_tensor = torch.as_tensor(np.asarray(batch_s), dtype=torch.float32)
        batch_a_tensor = torch.as_tensor(np.asarray(batch_a), dtype=torch.int64).unsqueeze(-1)
        #print("numpy_a_tensor_unsqueeze:{}".format(batch_a_tensor.shape))
        batch_r_tensor = torch.as_tensor(np.asarray(batch_r), dtype=torch.float32).unsqueeze(-1)
        batch_done_tensor = torch.as_tensor(np.asarray(batch_done), dtype=torch.float32).unsqueeze(-1)
        batch_s_next_tensor = torch.as_tensor(np.asarray(batch_s_next), dtype=torch.float32)

        return batch_s_tensor, batch_a_tensor, batch_r_tensor, batch_done_tensor, batch_s_next_tensor

class DQN(nn.Module):#小波变换
    def __init__(self,n_input,n_output):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(in_features=n_input,out_features=88),
            nn.Tanh(),
            nn.Linear(in_features=88,out_features=n_output)
        )

    def forward(self,x):
        return self.net(x)

    def act(self,obs):
        obs_tensor = torch.as_tensor(obs,dtype=torch.float32)
        q_value = self(obs_tensor.unsqueeze(0))
        max_q_idx = torch.argmax(input=q_value)
        action = max_q_idx.detach().item()
        return action




class Agent:
    def __init__(self,n_input,n_output):
        self.n_input = n_input
        self.n_output = n_output

        self.GAMMA = 0.99
        self.learning_rate = 1e-3
        self.memo = Replaymemory(self.n_input,self.n_output)

        self.Q_net = DQN(self.n_input,self.n_output)
        self.target_net = DQN(self.n_input,self.n_output)
        #测试网络
        self.test_net = DQN(self.n_input, self.n_output)

        self.optimizer = torch.optim.Adam(self.Q_net.parameters(),lr=self.learning_rate)