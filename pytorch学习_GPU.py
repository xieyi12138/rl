'''+-----------------------------------------------------------------------------+
| NVIDIA-SMI 419.72       Driver Version: 419.72       CUDA Version: 10.1     |
|-------------------------------+----------------------+----------------------+
| GPU  Name            TCC/WDDM | Bus-Id        Disp.A | Volatile Uncorr. ECC |
| Fan  Temp  Perf  Pwr:Usage/Cap|         Memory-Usage | GPU-Util  Compute M. |
|===============================+======================+======================|
|   0  GeForce MX250      WDDM  | 00000000:01:00.0 Off |                  N/A |
| N/A   39C    P0    N/A /  N/A |     64MiB /  2048MiB |      3%      Default |
+-------------------------------+----------------------+----------------------+

+-----------------------------------------------------------------------------+
| Processes:                                                       GPU Memory |
|  GPU       PID   Type   Process name                             Usage      |
|=============================================================================|
|  No running processes found                                                 |
+-----------------------------------------------------------------------------+
'''

import torch
from torch import nn
#print(torch.cuda.device_count())    #1

#定义了两个方便的函数， 这两个函数允许我们在不存在所需所有GPU的情况下运行代码
def try_gpu(i=0):  #@save
    """如果存在，则返回gpu(i)，否则返回cpu()"""
    if torch.cuda.device_count() >= i + 1:
        return torch.device(f'cuda:{i}')
    return torch.device('cpu')

def try_all_gpus():  #@save
    """返回所有可用的GPU，如果没有GPU，则返回[cpu(),]"""
    devices = [torch.device(f'cuda:{i}')
             for i in range(torch.cuda.device_count())]
    return devices if devices else [torch.device('cpu')]

#print(try_gpu(), try_gpu(10), try_all_gpus())   #try_gpu(), try_gpu(10), try_all_gpus()

#默认情况下，张量是在CPU上创建的
Y = torch.tensor([[1, 2, 3],[1, 2, 3]])
#print(y.device) #cpu


#在第一个gpu上创建张量变量X
X = torch.ones(2, 3, device=try_gpu())
#print(X)
'''tensor([[1., 1., 1.],
        [1., 1., 1.]], device='cuda:0')'''

#如果我直接运行X+Y
#print(X+Y)
#RuntimeError: Expected all tensors to be on the same device, but found at least two devices, cuda:0 and cpu!

#所以我们需要将X移到那里， 然后才能执行相加运算
Z = Y.cuda(0)
'''
print(Y)
print(Z)
print(X+Z)
tensor([[1, 2, 3],
        [1, 2, 3]])
tensor([[1, 2, 3],
        [1, 2, 3]], device='cuda:0')
tensor([[2., 3., 4.],
        [2., 3., 4.]], device='cuda:0')'''


#神经网络与GPU
net = nn.Sequential(nn.Linear(3, 1))
net = net.to(device=try_gpu())
print(net(X))
print(net[0].weight.data.device)
'''tensor([[0.4846],
        [0.4846]], device='cuda:0', grad_fn=<AddmmBackward>)
cuda:0'''




