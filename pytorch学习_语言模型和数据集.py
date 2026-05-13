import random
import torch
from d2l import torch as d2l

tokens = d2l.tokenize(d2l.read_time_machine())#列表当中每个元素是每一行
# 因为每个文本行不一定是一个句子或一个段落，因此我们把所有文本行拼接到一起
'''
for line in tokens: 这是外层的循环，它遍历tokens列表中的每一个元素，这里假设tokens是一个包含多个列表的列表（嵌套列表），每个内部列表代表一行文本或一组标记。
for token in line: 这是内层的循环，它遍历line内部列表中的每一个元素，假设这些元素是文本中的单词或标记。
token: 这是列表解析的输出表达式，它将每个内部循环中的token添加到最终的corpus列表中。'''

'''
corpus = [token for line in tokens for token in line]
#统计每个单词出现的频率，以及为单词分配索引
vocab = d2l.Vocab(corpus)
print(vocab.token_freqs[:10])
print(vocab.token_to_idx['the'])

#为了更好地理解，我们可以画出的词频图：
freqs = [freq for token, freq in vocab.token_freqs]
d2l.plot(freqs, xlabel='token: x', ylabel='frequency: n(x)',
         xscale='log', yscale='log')
'''


'''
#zip(corpus[:-1], corpus[1:]): zip 函数用于将两个可迭代对象中相同位置的元素打包成一个元组。
#这里，corpus[:-1] 表示去掉 corpus 列表的最后一个元素，
#而 corpus[1:] 表示去掉 corpus 列表的第一个元素。
#这样，zip 就会将相邻的元素组成一对，形成 bigram。
bigram_tokens = [pair for pair in zip(corpus[:-1], corpus[1:])]
bigram_vocab = d2l.Vocab(bigram_tokens)
#print(bigram_vocab.token_freqs[:10])

#在十个最频繁的词对中，有九个是由两个停用词组成的， 只有一个与“the time”有关。 我们再进一步看看三元语法的频率是否表现出相同的行为方式。
trigram_tokens = [triple for triple in zip(
    corpus[:-2], corpus[1:-1], corpus[2:])]
trigram_vocab = d2l.Vocab(trigram_tokens)
#print(trigram_vocab.token_freqs[:10])'''

'''[(('the', 'time', 'traveller'), 59), (('the', 'time', 'machine'), 30), 
(('the', 'medical', 'man'), 24), (('it', 'seemed', 'to'), 16), 
(('it', 'was', 'a'), 15), (('here', 'and', 'there'), 15), 
(('seemed', 'to', 'me'), 14), (('i', 'did', 'not'), 14), 
(('i', 'saw', 'the'), 13), (('i', 'began', 'to'), 13)]'''

'''
bigram_freqs = [freq for token, freq in bigram_vocab.token_freqs]
trigram_freqs = [freq for token, freq in trigram_vocab.token_freqs]
d2l.plot([freqs, bigram_freqs, trigram_freqs], xlabel='token: x',
         ylabel='frequency: n(x)', xscale='log', yscale='log',
         legend=['unigram', 'bigram', 'trigram'])'''





'''
#测试一下随机采样
num_steps = 5
corpus = list(range(35))
print(corpus)
#[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34]
corpus = corpus[random.randint(0, num_steps - 1):]
print(corpus)
#[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34]
num_subseqs = (len(corpus) - 1) // num_steps#//整数除法
print(num_subseqs)
#6
#range(0, num_subseqs * num_steps, num_steps): 这是一个使用 range 函数生成的迭代器，
# 它从0开始，以步长 num_steps 增加，直到 num_subseqs * num_steps
initial_indices = list(range(0, num_subseqs * num_steps, num_steps))
print(initial_indices)
#[0, 5, 10, 15, 20, 25]
#随机打乱
random.shuffle(initial_indices)
print(initial_indices)#[15, 20, 0, 10, 5, 25]
'''



'''
#重要：在两个batch之中的样本是随机的。
#在随机采样中，每个样本都是在原始的长序列上任意捕获的子序列。
#在迭代过程中，来自两个相邻的、随机的、小批量中的子序列不一定在原始序列上相邻。
#对于语言建模，目标是基于到目前为止我们看到的词元来预测下一个词元， 因此标签是移位了一个词元(字母)的原始序列
def seq_data_iter_random(corpus, batch_size, num_steps):  #@save
    """使用随机抽样生成一个小批量子序列"""
    # 从随机偏移量开始对序列进行分区，随机范围包括num_steps-1
    corpus = corpus[random.randint(0, num_steps - 1):]
    # 减去1，是因为我们需要考虑标签
    num_subseqs = (len(corpus) - 1) // num_steps
    # 长度为num_steps的子序列的起始索引
    initial_indices = list(range(0, num_subseqs * num_steps, num_steps))
    # 在随机抽样的迭代过程中，
    # 来自两个相邻的、随机的、小批量中的子序列不一定在原始序列上相邻
    random.shuffle(initial_indices)

    def data(pos):
        # 返回从pos位置开始的长度为num_steps的序列
        return corpus[pos: pos + num_steps]

    num_batches = num_subseqs // batch_size
    for i in range(0, batch_size * num_batches, batch_size):
        # 在这里，initial_indices包含子序列的随机起始索引
        initial_indices_per_batch = initial_indices[i: i + batch_size]
        X = [data(j) for j in initial_indices_per_batch]
        Y = [data(j + 1) for j in initial_indices_per_batch]
        yield torch.tensor(X), torch.tensor(Y)

my_seq = list(range(35))
for X, Y in seq_data_iter_random(my_seq, batch_size=2, num_steps=5):
    print('X: ', X, '\nY:', Y)'''

'''X:  tensor([[10, 11, 12, 13, 14],
        [20, 21, 22, 23, 24]]) 
Y: tensor([[11, 12, 13, 14, 15],
        [21, 22, 23, 24, 25]])
X:  tensor([[15, 16, 17, 18, 19],
        [ 5,  6,  7,  8,  9]]) 
Y: tensor([[16, 17, 18, 19, 20],
        [ 6,  7,  8,  9, 10]])
X:  tensor([[25, 26, 27, 28, 29],
        [ 0,  1,  2,  3,  4]]) 
Y: tensor([[26, 27, 28, 29, 30],
        [ 1,  2,  3,  4,  5]]) '''

'''X:  tensor([[26, 27, 28, 29, 30],
        [21, 22, 23, 24, 25]]) 
Y: tensor([[27, 28, 29, 30, 31],
        [22, 23, 24, 25, 26]])
X:  tensor([[16, 17, 18, 19, 20],
        [11, 12, 13, 14, 15]]) 
Y: tensor([[17, 18, 19, 20, 21],
        [12, 13, 14, 15, 16]])
X:  tensor([[ 1,  2,  3,  4,  5],
        [ 6,  7,  8,  9, 10]]) 
Y: tensor([[ 2,  3,  4,  5,  6],
        [ 7,  8,  9, 10, 11]])'''


#顺序分区测试
#num_tokens = ((len(corpus) - offset - 1) // batch_size) * batch_size，(len(corpus)不一定能全部包含在batch_size内
num_steps = 5
corpus = list(range(35))
batch_size = 2
offset = random.randint(0, num_steps)
print(offset)#3
num_tokens = ((len(corpus) - offset - 1) // batch_size) * batch_size
Xs = torch.tensor(corpus[offset: offset + num_tokens])
print(Xs)
Ys = torch.tensor(corpus[offset + 1: offset + 1 + num_tokens])
print(Ys)
'''tensor([ 3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20,
        21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32])
tensor([ 4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21,
        22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33])'''
Xs, Ys = Xs.reshape(batch_size, -1), Ys.reshape(batch_size, -1)
print(Xs)
'''tensor([[ 3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15, 16, 17],
        [18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32]])'''
num_batches = Xs.shape[1] // num_steps
print(num_batches)#3



'''def seq_data_iter_sequential(corpus, batch_size, num_steps):  #@save
    """使用顺序分区生成一个小批量子序列"""
    # 从随机偏移量开始划分序列
    offset = random.randint(0, num_steps)
    num_tokens = ((len(corpus) - offset - 1) // batch_size) * batch_size
    Xs = torch.tensor(corpus[offset: offset + num_tokens])
    Ys = torch.tensor(corpus[offset + 1: offset + 1 + num_tokens])
    Xs, Ys = Xs.reshape(batch_size, -1), Ys.reshape(batch_size, -1)
    num_batches = Xs.shape[1] // num_steps
    for i in range(0, num_steps * num_batches, num_steps):
        X = Xs[:, i: i + num_steps]
        Y = Ys[:, i: i + num_steps]
        yield X, Y
        
        
for X, Y in seq_data_iter_sequential(my_seq, batch_size=2, num_steps=5):
    print('X: ', X, '\nY:', Y)

X:  tensor([[ 0,  1,  2,  3,  4],
        [17, 18, 19, 20, 21]])
Y: tensor([[ 1,  2,  3,  4,  5],
        [18, 19, 20, 21, 22]])
X:  tensor([[ 5,  6,  7,  8,  9],
        [22, 23, 24, 25, 26]])
Y: tensor([[ 6,  7,  8,  9, 10],
        [23, 24, 25, 26, 27]])
X:  tensor([[10, 11, 12, 13, 14],
        [27, 28, 29, 30, 31]])
Y: tensor([[11, 12, 13, 14, 15],
        [28, 29, 30, 31, 32]])
'''







