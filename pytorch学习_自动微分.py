import torch
x = torch.arange(4.0)       #tensor([0., 1., 2., 3.])
x.requires_grad_(True)  # 等价于x=torch.arange(4.0,requires_grad=True)
#print(x.grad)  # 默认值是None

y = 2 * torch.dot(x, x)
#print(y)        #tensor(28., grad_fn=<MulBackward0>)
y.backward()
#print(x.grad)       #tensor([ 0.,  4.,  8., 12.]),反向传播一次后就可以计算出梯度


# 在默认情况下，PyTorch会累积梯度，我们需要清除之前的值
x.grad.zero_()
y = x.sum()
y.backward()
#print(x.grad)       #tensor([1., 1., 1., 1.])


#非标量变量的反向传播
#当y不是标量时，向量y关于向量x的导数的最自然解释是一个矩阵。 对于高阶和高维的y和x，求导的结果可以是一个高阶张量
# 对非标量调用backward需要传入一个gradient参数，该参数指定微分函数关于self的梯度。
# 本例只想求偏导数的和，所以传递一个1的梯度是合适的
x.grad.zero_()
y = x * x
# 等价于y.backward(torch.ones(len(x)))
y.sum().backward()      #y.sum还是一个标量呀，不是计算微分矩阵，而是单独计算批量中每个样本的偏导数之和。
#print(x.grad)       #tensor([0., 2., 4., 6.])

'''x.grad.zero_()
y = x * x
y.backward()
print(x.grad)'''#会报错的

'''这里可以分离y来返回一个新变量u，该变量与y具有相同的值， 
但丢弃计算图中如何计算y的任何信息。 换句话说，梯度不会向后流经u到x。 
因此，下面的反向传播函数计算z=u*x关于x的偏导数，
同时将u作为常数处理， 而不是z=x*x*x关于x的偏导数'''

x.grad.zero_()
y = x * x
u = y.detach()
z = u * x
z.sum().backward()
print(x.grad == u)      #tensor([True, True, True, True])










