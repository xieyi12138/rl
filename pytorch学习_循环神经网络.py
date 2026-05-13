import torch
from d2l import torch as d2l
'''def load_data_time_machine(batch_size, num_steps,  #@save
                           use_random_iter=False, max_tokens=10000):
    """返回时光机器数据集的迭代器和词表"""
    data_iter = SeqDataLoader(
        batch_size, num_steps, use_random_iter, max_tokens)
    return data_iter, data_iter.vocab
    
'''
#隐状态X*W_xh+H*W_hh的计算，相当于X和H的拼接与W_xh和W_hh拼接的矩阵乘法
#X、W_xh、H和W_hh， 它们的形状分别为，、，、，和，。 分别将X乘以W_xh，将H乘以W_hh， 然后将这两个乘法相加，我们得到一个形状为，的矩阵
X, W_xh = torch.normal(0, 1, (3, 1)), torch.normal(0, 1, (1, 4))
H, W_hh = torch.normal(0, 1, (3, 4)), torch.normal(0, 1, (4, 4))
print(torch.matmul(X, W_xh) + torch.matmul(H, W_hh))
#现在，我们沿列（轴1）拼接矩阵X和H， 沿行（轴0）拼接矩阵W_xh和W_hh。
# 这两个拼接分别产生形状(3,5)和形状(5,4)的矩阵。 再将这两个拼接的矩阵相乘， 我们得到与上面相同形状的输出矩阵。
print(torch.matmul(torch.cat((X, H), 1), torch.cat((W_xh, W_hh), 0)))
'''tensor([[-0.9479,  1.4795, -2.7313,  1.1191],
        [-1.2027,  1.2389, -1.9132,  2.5502],
        [ 1.1935,  1.4222,  1.6745, -1.4613]])
tensor([[-0.9479,  1.4795, -2.7313,  1.1191],
        [-1.2027,  1.2389, -1.9132,  2.5502],
        [ 1.1935,  1.4222,  1.6745, -1.4613]])'''











