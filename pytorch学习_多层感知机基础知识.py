import torch
from torch import nn
from d2l import torch as d2l




#ReLU函数通过将相应的活性值设为0，仅保留正元素并丢弃所有负元素
x = torch.arange(-8.0, 8.0, 0.1, requires_grad=True)
y = torch.relu(x)
#d2l.plot(x.detach(), y.detach(), 'x', 'relu(x)', figsize=(5, 2.5))
#绘制ReLU函数的导数。
y.backward(torch.ones_like(x), retain_graph=True)#不能张量对张量求导
#d2l.plot(x.detach(), x.grad, 'x', 'grad of relu', figsize=(5, 2.5))



#绘制sigmoid函数。 注意，当输入接近0时，sigmoid函数接近线性变换。
y = torch.sigmoid(x)
#d2l.plot(x.detach(), y.detach(), 'x', 'sigmoid(x)', figsize=(5, 2.5))
# 清除以前的梯度
x.grad.data.zero_()
y.backward(torch.ones_like(x),retain_graph=True)
#d2l.plot(x.detach(), x.grad, 'x', 'grad of sigmoid', figsize=(5, 2.5))


#tanh函数关于坐标系原点中心对称
y = torch.tanh(x)
#d2l.plot(x.detach(), y.detach(), 'x', 'tanh(x)', figsize=(5, 2.5))
# 清除以前的梯度
x.grad.data.zero_()
y.backward(torch.ones_like(x),retain_graph=True)
d2l.plot(x.detach(), x.grad, 'x', 'grad of tanh', figsize=(5, 2.5))





