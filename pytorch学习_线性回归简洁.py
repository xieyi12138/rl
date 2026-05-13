import numpy as np
import torch
from torch.utils import data
from d2l import torch as d2l
from torch import nn

#生成数据
true_w = torch.tensor([2, -3.4])
true_b = 4.2
features, labels = d2l.synthetic_data(true_w, true_b, 1000) #features是1000x2，lables是1000x1


#读取数据集
def load_array(data_arrays, batch_size, is_train=True):  #@save
    """构造一个PyTorch数据迭代器"""
    dataset = data.TensorDataset(*data_arrays)#用来构建x和y的对应关系
    return data.DataLoader(dataset, batch_size, shuffle=is_train)#打乱并分组，返回的是x,y

batch_size = 10
data_iter = load_array((features, labels), batch_size)
#y= (features, labels)这是一个元组关系

#定义模型
# nn是神经网络的缩写，只有一个线性层
net = nn.Sequential(
    nn.Linear(2, 1)
)

#初始化模型参数
net[0].weight.data.normal_(0, 0.01)     #net 是你定义的神经网络模型
                                        #[0] 表示你正在访问该神经网络中的第一个层（假设你的神经网络是由多个层组成的）
                                        # weight 表示你正在访问这个层的权重参数
                                        #data 表示你正在访问这些权重参数的数值。
                                        #normal_(0, 0.01) 是一个用于PyTorch张量的方法，用来对张量中的数值进行正态分布初始化。
                                        # 这里的 (0, 0.01) 表示了正态分布的均值和标准差。
net[0].bias.data.fill_(0)



#定义损失函数
loss = nn.MSELoss()#定义好的均方误差损失函数

#定义优化算法
trainer = torch.optim.SGD(net.parameters(), lr=0.03)
#就是梯度下降的优化算法
'''def sgd(params, lr, batch_size):  #@save  #params指的是联合参数[w,b],w是2x1
    """小批量随机梯度下降"""
    with torch.no_grad():
        for param in params:
            param -= lr * param.grad / batch_size
            param.grad.zero_()'''



num_epochs = 3
for epoch in range(num_epochs):
    for X, y in data_iter:
        #nn.MSELoss() 对每个样本计算了平方差，然后对这些平方差取平均，最终得到一个标量的损失。
        l = loss(net(X) ,y)
        trainer.zero_grad()
        l.backward()
        trainer.step()
    l = loss(net(features), labels)#这个是真实样本的损失值
    print(f'epoch {epoch + 1}, loss {l:f}')#打印出每次循环的损失值


w = net[0].weight.data
print('w的估计误差：', true_w - w.reshape(true_w.shape))
b = net[0].bias.data
print('b的估计误差：', true_b - b)

