import torch
import torch.nn.functional as F
from torch import nn


class CenteredLayer(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, X):
        return X - X.mean()

layer = CenteredLayer()
#print(layer(torch.FloatTensor([1, 2, 3, 4, 5])))  #tensor([-2., -1.,  0.,  1.,  2.])

#现在，我们可以将层作为组件合并到更复杂的模型中。
net = nn.Sequential(nn.Linear(8, 128), CenteredLayer())
#作为额外的健全性检查，我们可以在向该网络发送随机数据后，检查均值是否为0。
#由于我们处理的是浮点数，因为存储精度的原因，我们仍然可能会看到一个非常小的非零数
Y = net(torch.rand(4, 8))
#print(Y.mean())     #tensor(6.9849e-10, grad_fn=<MeanBackward0>)



#带参数的层
class MyLinear(nn.Module):
    def __init__(self, in_units, units):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(in_units, units))
        self.bias = nn.Parameter(torch.randn(units,))
    def forward(self, X):
        linear = torch.matmul(X, self.weight.data) + self.bias.data
        return F.relu(linear)

linear = MyLinear(5, 3)
#print(linear.weight)
'''Parameter containing:
tensor([[ 1.1138, -0.2055, -0.1650],
        [ 1.2511,  0.4277,  2.1203],
        [ 0.6534, -0.1788,  0.0550],
        [-1.2866, -0.7177,  1.5651],
        [-0.2057, -0.6416,  0.4629]], requires_grad=True)'''

#print(linear(torch.rand(2, 5)))
'''tensor([[0.0000, 3.1029, 0.0000],
        [0.0000, 2.3468, 0.0000]])'''

#我们还可以使用自定义层构建模型，就像使用内置的全连接层一样使用自定义层
net = nn.Sequential(MyLinear(64, 8), MyLinear(8, 1))
print(net(torch.rand(2, 64)))
'''tensor([[0.0000],
        [3.0415]])'''

