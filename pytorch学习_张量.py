import numpy as np
import random
import torch
#产生一个未初始化的张量
x = torch.empty(2,3)
#print(x)  #tensor([[1.0102e-38, 8.9082e-39, 9.2755e-39],
           #        [1.0837e-38, 8.4490e-39, 9.2755e-39]])


#从list列表中产生
data =[[1,2],[3,4]]
#print(data)  #list类型 [[1, 2], [3, 4]]
x_data = torch.tensor(data)
#print(x_data)         #tensor([[1, 2],
                      #       [3, 4]])






#从numpy数组中产生
np_array = np.array(data)
#print(np_array)  #[[1 2]
                 # [3 4]]
x_np = torch.from_numpy(np_array)
#print(x_np)     #tensor([[1, 2],
                #        [3, 4]], dtype=torch.int32)



#从一个张量中产生，数字大小无关，只保留维数和数据类型
x_ones = torch.ones_like(x_data)
x_rand= torch.rand_like(x_data,dtype=torch.float)
#print(x_ones)    #tensor([[1, 1],
                 #        [1, 1]])
#print(x_rand)    #tensor([[0.4786, 0.3321],
                 #        [0.6402, 0.6032]])




#随机或常量值张量
shape = (2,3) #tuple元组类型
rand_tensor = torch.rand(shape)
ones_tensor = torch.rand(shape)
zeros_tensor = torch.rand(shape)
#print(f"Random Tensor: \n {rand_tensor} \n")
#print(f"Ones Tensor: \n {ones_tensor} \n")
#print(f"Zeros Tensor: \n {zeros_tensor}")

'''Random Tensor: 
 tensor([[0.1265, 0.1440, 0.1357],
        [0.4143, 0.7616, 0.5498]]) 

Ones Tensor: 
 tensor([[0.7243, 0.7025, 0.8107],
        [0.2798, 0.7041, 0.1218]]) 

Zeros Tensor: 
 tensor([[0.8072, 0.1078, 0.2897],
        [0.0230, 0.8412, 0.3594]])'''



#张量的属性
tensor = torch.rand(3,4)
#print(f"shape of tensor:{tensor.shape}")
#print(f"datatype of tensor:{tensor.dtype}")
#print(f"device tensor is stored on:{tensor.device}")
#print(tensor.shape)
'''shape of tensor:torch.Size([3, 4])
datatype of tensor:torch.float32
device tensor is stored on:cpu
torch.Size([3, 4])'''




#张量的索引切片操作
tensor = torch.rand(4,4)
#print('tensor:',tensor)
#print('first row:',tensor[0])#输出第一行
#print('last row:',tensor[-1])#输出最后一行
#print('last row:',tensor[3]) #输出最后一行
#print('first column:',tensor[:,0])#输出第一列
#print('first column:',tensor[...,0])#输出第一列
#print('last column:',tensor[:,-1])#输出最后一列
#print('last column:',tensor[...,-1])#输出最后一列
tensor[:,1]=0
#print('update tensor；',tensor)
'''tensor: tensor([[0.1412, 0.3445, 0.1679, 0.8188],
        [0.6016, 0.0242, 0.1397, 0.8145],
        [0.6342, 0.1370, 0.4612, 0.9273],
        [0.4363, 0.0310, 0.7533, 0.2683]])
first row: tensor([0.1412, 0.3445, 0.1679, 0.8188])
last row: tensor([0.4363, 0.0310, 0.7533, 0.2683])
last row: tensor([0.4363, 0.0310, 0.7533, 0.2683])
first column: tensor([0.1412, 0.6016, 0.6342, 0.4363])
first column: tensor([0.1412, 0.6016, 0.6342, 0.4363])
last column: tensor([0.8188, 0.8145, 0.9273, 0.2683])
last column: tensor([0.8188, 0.8145, 0.9273, 0.2683])
update tensor； tensor([[0.1412, 0.0000, 0.1679, 0.8188],
        [0.6016, 0.0000, 0.1397, 0.8145],
        [0.6342, 0.0000, 0.4612, 0.9273],
        [0.4363, 0.0000, 0.7533, 0.2683]])'''






#张量的数学运算
x = torch.rand(2,3)
y = torch.rand(2,3)
#print(x)
#print(y)
'''
#张量的加法
z1 = x+y
z2 = torch.add(x,y)
print(z1)
print(z2)'''

'''tensor([[0.1089, 0.6177, 0.1198],
        [0.9347, 0.5017, 0.6729]])
tensor([[0.7133, 0.7975, 0.3427],
        [0.4844, 0.2906, 0.9301]])
tensor([[0.8222, 1.4153, 0.4625],
        [1.4191, 0.7923, 1.6030]])
tensor([[0.8222, 1.4153, 0.4625],
        [1.4191, 0.7923, 1.6030]])
        y.add_(x)  # 将 x 加到 y，会改变原本的y变量'''



#张量的减法
z1 = x-y
z2 = torch.sub(x,y)
#print(z1)
#print(z2)
'''tensor([[0.6295, 0.0489, 0.7780],
        [0.6008, 0.0801, 0.7110]])
tensor([[0.1967, 0.1209, 0.4799],
        [0.7065, 0.2341, 0.5314]])
tensor([[ 0.4327, -0.0720,  0.2980],
        [-0.1057, -0.1540,  0.1796]])
tensor([[ 0.4327, -0.0720,  0.2980],
        [-0.1057, -0.1540,  0.1796]])'''

#张量的乘法
z1 = x * y
z2 = torch.mul(x, y)
#print(z1)
#print(z2)
'''tensor([[0.2044, 0.4780, 0.2441],
        [0.2134, 0.9776, 0.8718]])
tensor([[0.1957, 0.1478, 0.7708],
        [0.2680, 0.9034, 0.7781]])
tensor([[0.0400, 0.0707, 0.1882],
        [0.0572, 0.8831, 0.6783]])
tensor([[0.0400, 0.0707, 0.1882],
        [0.0572, 0.8831, 0.6783]])'''


#张量的除法
# 张量除法(使用 / 或者 torch.div 表示)
z1 = x / y
z2 = torch.div(x, y)
#print(z1)
#print(z2)
'''tensor([[0.2580, 0.5598, 0.3339],
        [0.9109, 0.0307, 0.2750]])
tensor([[0.3007, 0.4418, 0.5793],
        [0.1565, 0.9455, 0.6754]])
tensor([[0.8578, 1.2670, 0.5763],
        [5.8206, 0.0325, 0.4071]])
tensor([[0.8578, 1.2670, 0.5763],
        [5.8206, 0.0325, 0.4071]])'''

'''
#张量的重塑
x = torch.randn(4, 4)
y = x.view(16)  # 指定改变后的大小
z = x.view(2, 8)  # 等价于z = x.view(-1, 8) # size -1 从其他维度推断
print(x.size(), y.size(), z.size())
print(x)
print(y)
print(z)'''
'''tensor([[0.7191, 0.7999, 0.6913],
        [0.7649, 0.1177, 0.0030]])
tensor([[0.3536, 0.9630, 0.7317],
        [0.6095, 0.4836, 0.0533]])
torch.Size([4, 4]) torch.Size([16]) torch.Size([2, 8])
tensor([[-0.0404, -0.9352,  1.1220,  0.7304],
        [-0.0826, -0.1344, -1.0036,  0.3645],
        [ 0.4313,  1.2378, -0.6963,  2.8323],
        [ 1.1868, -0.6263, -0.2625,  1.0462]])
tensor([-0.0404, -0.9352,  1.1220,  0.7304, -0.0826, -0.1344, -1.0036,  0.3645,
         0.4313,  1.2378, -0.6963,  2.8323,  1.1868, -0.6263, -0.2625,  1.0462])
tensor([[-0.0404, -0.9352,  1.1220,  0.7304, -0.0826, -0.1344, -1.0036,  0.3645],
        [ 0.4313,  1.2378, -0.6963,  2.8323,  1.1868, -0.6263, -0.2625,  1.0462]])'''



#张量的连接
x = torch.randn(2, 2)
y = torch.cat([x,x,x],dim=1)
z = torch.cat([x,x,x],dim=0)#按列连接
print(x)
print(y)
print(z)
'''tensor([[0.2054, 1.0591],
        [1.1410, 0.6144]])
tensor([[0.2054, 1.0591, 0.2054, 1.0591, 0.2054, 1.0591],
        [1.1410, 0.6144, 1.1410, 0.6144, 1.1410, 0.6144]])
tensor([[0.2054, 1.0591],
        [1.1410, 0.6144],
        [0.2054, 1.0591],
        [1.1410, 0.6144],
        [0.2054, 1.0591],
        [1.1410, 0.6144]])'''

#将 Tensor 类型的变量转为 NumPy 类型
x = torch.randn(2, 2)
y=x.numpy()



'''
#对于只包含1个元素的张量，我们可以使用item()将其转换成Python中的数字类型。
x = torch.randn(2, 2)
agg = x.sum()
agg_item = agg.item()
print(x)
print(agg)
print(agg_item, type(agg_item))'''

