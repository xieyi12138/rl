import torch

x = torch.arange(4, dtype=torch.float32)
#print(x, x.sum())           #tensor([0., 1., 2., 3.]) tensor(6.)

A = torch.arange(20, dtype=torch.float32).reshape(5, 4)
#axis=0表示沿列求和
A_sum_axis0 = A.sum(axis=0)
#print(A_sum_axis0, A_sum_axis0.shape)       #tensor([40., 45., 50., 55.]) torch.Size([4])


#axis=1表示沿行求和
A_sum_axis1 = A.sum(axis=1)
#print(A_sum_axis1, A_sum_axis1.shape)      #tensor([ 6., 22., 38., 54., 70.]) torch.Size([5])


#有时在调用函数来计算总和或均值时保持轴数不变会很有用。
sum_A = A.sum(axis=1, keepdims=True)
#print(sum_A)
'''tensor([[ 6.],
        [22.],
        [38.],
        [54.],
        [70.]])'''


#另一个最基本的操作之一是点积。 给定两个向量， 它们的点积（dot product）
# 转置相乘是相同位置的按元素乘积的和：
y = torch.ones(4, dtype = torch.float32)
#print(x, y, torch.dot(x, y))       #tensor([0., 1., 2., 3.]) tensor([1., 1., 1., 1.]) tensor(6.)


#A是5x4，x是4x1的
print(torch.mv(A,x))
#print(torch.mm(A,x))会报错，要求两者必须是矩阵

#矩阵矩阵乘法
B = torch.ones(4, 3)
torch.mm(A, B)
'''tensor([[ 6.,  6.,  6.],
        [22., 22., 22.],
        [38., 38., 38.],
        [54., 54., 54.],
        [70., 70., 70.]])'''



#范数，L2范数是向量元素平方和的平方根
u = torch.tensor([3.0, -4.0])
print(torch.norm(u))        #tensor(5.)













