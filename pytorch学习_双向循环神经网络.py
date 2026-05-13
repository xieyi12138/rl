#双向循环神经网络的一个关键特性是：使用来自序列两端的信息来估计输出。
#也就是说，我们使用来自过去和未来的观测信息来预测当前的观测。
#但是在对下一个词元进行预测的情况中，这样的模型并不是我们所需的。
#因为在预测下一个词元时，我们终究无法知道下一个词元的下文是什么， 所以将不会得到很好的精度。
#具体地说，在训练期间，我们能够利用过去和未来的数据来估计现在空缺的词；
#而在测试期间，我们只有过去的数据，因此精度将会很差。 下面的实验将说明这一点。



#尽管模型产出的困惑度是合理的， 该模型预测未来词元的能力却可能存在严重缺陷
import torch
from torch import nn
from d2l import torch as d2l

# 加载数据
batch_size, num_steps, device = 32, 35, d2l.try_gpu()
train_iter, vocab = d2l.load_data_time_machine(batch_size, num_steps)
# 通过设置“bidirective=True”来定义双向LSTM模型
vocab_size, num_hiddens, num_layers = len(vocab), 256, 2
num_inputs = vocab_size
lstm_layer = nn.LSTM(num_inputs, num_hiddens, num_layers, bidirectional=True)
model = d2l.RNNModel(lstm_layer, len(vocab))
model = model.to(device)
# 训练模型
num_epochs, lr = 500, 1
d2l.train_ch8(model, train_iter, vocab, lr, num_epochs, device)
