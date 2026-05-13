import torch
from torch import nn
from torch.nn import functional as F

x = torch.arange(4)
#save是以重写的方式来写文件的
torch.save(x, 'x-file')


#现在可以将存储在文件中的数据读回内存。
x2 = torch.load('x-file')
#print(x2)       #tensor([0, 1, 2, 3])

#存储一个张量列表，然后把它们读回内存
y = torch.zeros(4)
torch.save([x, y],'x-files')
x2, y2 = torch.load('x-files')
#print(x2, y2)   #tensor([0, 1, 2, 3]) tensor([0., 0., 0., 0.])


#可以写入或读取从字符串映射到张量的字典。 当我们要读取或写入模型中的所有权重时，这很方便
mydict = {'x': x, 'y': y}
torch.save(mydict, 'mydict')
mydict2 = torch.load('mydict')
#print(mydict2)  #{'x': tensor([0, 1, 2, 3]), 'y': tensor([0., 0., 0., 0.])}


#加载和保存模型参数
#深度学习框架提供了内置函数来保存和加载整个网络。 需要注意的一个重要细节是，这将保存模型的参数而不是保存整个模型。
class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden = nn.Linear(20, 256)
        self.output = nn.Linear(256, 10)

    def forward(self, x):
        return self.output(F.relu(self.hidden(x)))

net = MLP()
X = torch.randn(size=(2, 20))
Y = net(X)
#将模型的参数存储在一个叫做“mlp.params”的文件中
torch.save(net.state_dict(), 'mlp.params')
#实例化了原始多层感知机模型的一个备份。 这里我们不需要随机初始化模型参数，而是直接读取文件中存储的参数
clone = MLP()
clone.load_state_dict(torch.load('mlp.params'))
clone.eval()#作用是将一个模型克隆（复制）并设置为评估（推断）模式。这通常用于在测试或推断阶段，以确保模型不会执行训练时的操作


#测试两个结果是否相同
Y_clone = clone(X)
print(Y_clone == Y)
'''tensor([[True, True, True, True, True, True, True, True, True, True],
        [True, True, True, True, True, True, True, True, True, True]])'''





