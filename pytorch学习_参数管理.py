import torch
from torch import nn

net = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 1))
X = torch.rand(size=(2, 4))
#print(net(X))
'''tensor([[0.0007],
        [0.0740]], grad_fn=<AddmmBackward0>)'''

#print(net[2].state_dict())
#OrderedDict([('weight', tensor([[-0.3308, -0.3083,  0.3147, -0.0842, -0.0120,  0.1840,  0.3402, -0.2131]])), ('bias', tensor([-0.3500]))])

'''
print(type(net[2].bias))
print(net[2].bias)
print(net[2].bias.data)
<class 'torch.nn.parameter.Parameter'>
Parameter containing:
tensor([-0.2899], requires_grad=True)
tensor([-0.2899])'''


'''参数是复合的对象，包含值、梯度和额外信息。 这就是我们需要显式参数值的原因。 
除了值之外，我们还可以访问每个参数的梯度。 
在上面这个网络中，由于我们还没有调用反向传播，所以参数的梯度处于初始状态。'''
#print(net[2].weight.grad == None)       #True

'''
#一次性访问所有参数
#一次性访问net0的所有参数
print(*[(name, param.shape) for name, param in net[0].named_parameters()])
#一次性访问net的所有参数，包括net0和net2的参数，net1的网络中没有参数
print(*[(name, param.shape) for name, param in net.named_parameters()])'''

#print(net.state_dict()['2.bias'].data)      #tensor([0.0080])


def block1():
    return nn.Sequential(nn.Linear(4, 8), nn.ReLU(),
                         nn.Linear(8, 4), nn.ReLU())

def block2():
    net = nn.Sequential()
    for i in range(4):
        # 在这里嵌套,会生成类似于 "block 0"、"block 1"、"block 2" 等名称，其中 i 是循环变量。
        #每次循环，都会创建一个带有不同名称的子模块，这些子模块按照循环的次数嵌套在 net 中
        net.add_module(f'block {i}', block1())
    return net

rgnet = nn.Sequential(block2(), nn.Linear(4, 1))
rgnet(X)
#print(rgnet)
'''Sequential(
  (0): Sequential(
    (block 0): Sequential(
      (0): Linear(in_features=4, out_features=8, bias=True)
      (1): ReLU()
      (2): Linear(in_features=8, out_features=4, bias=True)
      (3): ReLU()
    )
    (block 1): Sequential(
      (0): Linear(in_features=4, out_features=8, bias=True)
      (1): ReLU()
      (2): Linear(in_features=8, out_features=4, bias=True)
      (3): ReLU()
    )
    (block 2): Sequential(
      (0): Linear(in_features=4, out_features=8, bias=True)
      (1): ReLU()
      (2): Linear(in_features=8, out_features=4, bias=True)
      (3): ReLU()
    )
    (block 3): Sequential(
      (0): Linear(in_features=4, out_features=8, bias=True)
      (1): ReLU()
      (2): Linear(in_features=8, out_features=4, bias=True)
      (3): ReLU()
    )
  )
  (1): Linear(in_features=4, out_features=1, bias=True)
)'''


'''
#内置的初始化
#下面的代码将所有权重参数初始化为标准差为0.01的高斯随机变量， 且将偏置参数设置为0。
def init_normal(m):
    if type(m) == nn.Linear:
        nn.init.normal_(m.weight, mean=0, std=0.01)
        nn.init.zeros_(m.bias)
net.apply(init_normal)
print(net[0].weight.data[0], net[0].bias.data[0])
#tensor([-0.0134,  0.0088, -0.0008,  0.0169]) tensor(0.)'''


'''
#可以使用constant将参数定义为常数
def init_constant(m):
    if type(m) == nn.Linear:
        nn.init.constant_(m.weight, 1)
        nn.init.zeros_(m.bias)
net.apply(init_constant)
print(net[0].weight.data[0], net[0].bias.data[0])
#tensor([1., 1., 1., 1.]) tensor(0.)'''


'''
#对某些块应用不同的初始化方法。
#例如，下面我们使用Xavier初始化方法初始化第一个神经网络层， 然后将第三个神经网络层初始化为常量值42。
def init_xavier(m):
    if type(m) == nn.Linear:
        nn.init.xavier_uniform_(m.weight)#这是一种初始化方法
def init_42(m):
    if type(m) == nn.Linear:
        nn.init.constant_(m.weight, 42)

net[0].apply(init_xavier)
net[2].apply(init_42)
print(net[0].weight.data[0])
print(net[2].weight.data)
'''



#参数绑定：有时我们希望在多个层间共享参数： 我们可以定义一个稠密层，然后使用它的参数来设置另一个层的参数
# 我们需要给共享层一个名称，以便可以引用它的参数
shared = nn.Linear(8, 8)
net = nn.Sequential(nn.Linear(4, 8), nn.ReLU(),
                    shared, nn.ReLU(),
                    shared, nn.ReLU(),
                    nn.Linear(8, 1))
net(X)
# 检查参数是否相同
print(net[2].weight.data[0] == net[4].weight.data[0])
net[2].weight.data[0, 0] = 100#只改变其中一个层的参数，看其他的参数是否改变
# 确保它们实际上是同一个对象，而不只是有相同的值
print(net[2].weight.data[0] == net[4].weight.data[0])
'''tensor([True, True, True, True, True, True, True, True])
tensor([True, True, True, True, True, True, True, True])'''




