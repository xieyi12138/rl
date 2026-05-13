import torch
from torch import nn
from d2l import torch as d2l

batch_size = 256
train_iter, test_iter = d2l.load_data_fashion_mnist(batch_size)


# PyTorch不会隐式地调整输入的形状。因此，
# 我们在线性层前定义了展平层（flatten），来调整网络输入的形状
net = nn.Sequential(
    nn.Flatten(),
    nn.Linear(784, 10))


#这个m指的是神经网络各个层，nn.Linear现在是这个网络的第二个层，这个会对w和b进行修改
def init_weights(m):
    if type(m) == nn.Linear:
        nn.init.normal_(m.weight, std=0.01)
net.apply(init_weights);

#打印出参数结果
w = net[1].weight.data
b = net[1].bias.data
print(w)
print(b)

#直接实现了softmax函数的损失值
loss = nn.CrossEntropyLoss()

trainer = torch.optim.SGD(net.parameters(), lr=0.1)
num_epochs = 10
d2l.train_ch3(net, train_iter, test_iter, loss, num_epochs, trainer)#+这个地方应该是两层循环
#参考一下代码
'''num_epochs = 3
for epoch in range(num_epochs):
    for X, y in data_iter:
        l = loss(net(X) ,y)
        trainer.zero_grad()
        l.backward()
        trainer.step()
    l = loss(net(features), labels)#这个是真实样本的损失值
    print(f'epoch {epoch + 1}, loss {l:f}')#打印出每次循环的损失值'''



