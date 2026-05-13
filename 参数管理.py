import torch
from torch import nn
from torch.nn import functional as F


import torch
from torch import nn

#具有单隐藏层的多层感知机
net = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 1))
X = torch.rand(size=(2, 4))
#print(net(X))

'''
#参数访问
print(net[2].state_dict())
print(net[2].weight.data)
print(net[2].bias.data)
OrderedDict([('weight', tensor([[ 0.1546,  0.3030, -0.1076,  0.0962,  0.2975, -0.0768,  0.1954,  0.0666]])), ('bias', tensor([0.1785]))])
tensor([[ 0.1546,  0.3030, -0.1076,  0.0962,  0.2975, -0.0768,  0.1954,  0.0666]])
tensor([0.1785])'''


'''
print(type(net[2].bias))        #<class 'torch.nn.parameter.Parameter'>
print(net[2].bias)
#Parameter containing:
#tensor([0.0537], requires_grad=True)
print(net[2].bias.data)         #tensor([0.0537])
# 在上面这个网络中，由于我们还没有调用反向传播，所以参数的梯度处于初始状态。
print(net[2].weight.grad == None)      #True'''


#一次性访问所有参数
print(*[(name, param.shape) for name, param in net[0].named_parameters()])
#('weight', torch.Size([8, 4])) ('bias', torch.Size([8]))
print(*[(name, param.data) for name, param in net[0].named_parameters()])
'''('weight', tensor([[ 0.4316, -0.3729,  0.1220,  0.1145],
        [ 0.3588, -0.4408, -0.0895,  0.3547],
        [-0.1066,  0.4542,  0.1023, -0.2646],
        [-0.0771,  0.1865, -0.4550,  0.1367],
        [-0.1920,  0.4978,  0.4048, -0.0201],
        [-0.3530, -0.1748, -0.0078,  0.0444],
        [-0.4244, -0.1068,  0.3943, -0.2611],
        [-0.4126, -0.1025, -0.3331,  0.2157]])) ('bias', tensor([-0.0067, -0.4855, -0.0144,  0.1881, -0.3263,  0.2743,  0.3207, -0.3083]))'''

