import sys
'''
import math
def C(n,k):
    return math.comb(n, k)
n = int(input())
a = list(map(int,input().split()))
max_a = a[0]
count = 1
for i in range(1,len(a)):
    if a[i]>max_a:
        max_a = a[i]
        count = 1
    else:
        count = count+1
if max_a==1:
    print(1)
#小于最大值的格式
count_s = n-count
ans = 0
#选取几个数字
for i in range(1,n+1):
    #偶数
    if i%2==0:
        if (i+2)//2<=count and (i-2)//2<=n-(i+2)//2:
            ans = ans+C(count,(i+2)//2)*C(n-(i+2)//2,(i-2)//2)
    else:
        if (i+1)//2<=count and (i-1)//2<=n-(i+1)//2:
            ans = ans+C(count,(i+1)//2)*C(n-(i+1)//2,(i-1)//2)
print(ans%(1e9+7))
'''

'''
n,x = map(int,input().split())
w = []
v = []
for i in range(0,n):
    w_i,v_i = map(int,input().split())
    w.append(w_i)
    v.append(v_i)
ans = 0
for i in range(0,n):
    if x>=w[i]:
        ans = ans+v[i]
        x = x-w[i]
    else:
        continue
print(ans)
'''
'''
s = list(input())
k = int(input())
t = ['*']*k
l = s+t

i = 0
j = len(l) - 1
flag = 1
while i<j:
    if l[i]!=l[j]:
        if l[j]=='*':
            l[j]=l[i]
        else:
            flag = 0
            break
    i = i+1
    j = j-1
if flag == 1:
    print(''.join(l[-k:]))
    sys.exit()

l = t+s

i = 0
j = len(l) - 1
flag = 1
while i<j:
    if l[i]!=l[j]:
        if l[i]=='*':
            l[i]=l[j]
        else:
            flag = 0
            break
    i = i+1
    j = j-1
if flag == 1:
    print(''.join(l[0:k]))
    sys.exit()
print(-1)
'''
'''
from collections import defaultdict
import math

# 输入处理
n, m = map(int, input().split())
occupied = input()
graph = defaultdict(list)
for _ in range(m):
    u, v = map(int, input().split())
    graph[u].append(v)
    graph[v].append(u)

# 划分连通分量
visited = [False] * (n + 1)
component = [0] * (n + 1)
comp_id = 0
count = defaultdict()
def dfs(node, comp):
    visited[node] = True
    if comp not in count:
        count[comp] =1
    else:
        count[comp] = count[comp]+1
    component[node] = comp
    for neighbor in graph[node]:
        if not visited[neighbor] and occupied[neighbor - 1] == '1':
            dfs(neighbor, comp)

for i in range(1, n + 1):
    if not visited[i] and occupied[i - 1] == '1':
        comp_id += 1
        dfs(i, comp_id)

# 计算每个未占领城市的收益并选择最优城市
max_profit = 0
best_city = 0
for i in range(1, n + 1):
    if occupied[i - 1] == '0':
        profit = set()
        for neighbor in graph[i]:
            if occupied[neighbor - 1] == '1':
                #这里是联通分量的标号
                profit.add(component[neighbor])
        count_pro = 0
        #计算联通分量里城市的数量
        for p in profit:
            count_pro = count_pro+count[p]
        if count_pro > max_profit:
            max_profit = count_pro
            best_city = i
        elif count_pro == max_profit and i < best_city:
            best_city = i

print(best_city, math.comb(max_profit+1,2))
'''
'''
n = int(input())
a = list(map(int,input().split()))

count_ji = 0
count_o = 0
for i in range(0,n):
    if a[i]%2==0:
        count_o = count_o+1
    else:
        count_ji = count_ji+1
if count_ji ==0:
    print(0)
if count_o==0:
    print(-1)
print(count_ji)
'''
'''
import sys
from collections import defaultdict

# 读取文档数量
N = int(sys.stdin.readline().strip())

# 存储文档和类别
documents = []
positive_count = 0
negative_count = 0

for _ in range(N):
    line = sys.stdin.readline().strip().split('\t')
    label = line[0]
    text = line[1].split()
    documents.append((label, text))
    if label == 'positive':
        positive_count += 1
    elif label == 'negative':
        negative_count += 1

# 读取需要选择的特征数
k = int(sys.stdin.readline().strip())

# 构建词频字典：统计每个词在 positive 和 negative 中出现的次数
word_freq = defaultdict(lambda: {'positive': 0, 'negative': 0})
for label, text in documents:
    # 去重：一个词在一个文档中只算一次（文档级出现与否）
    seen = set()
    for word in text:
        if word not in seen:
            word_freq[word][label] += 1
            seen.add(word)

# 计算每个词的卡方统计量
chi_square_scores = {}
for word, counts in word_freq.items():
    O11 = counts['positive']      # 词出现且为 positive
    O12 = counts['negative']      # 词出现且为 negative
    O21 = positive_count - O11    # 词未出现但为 positive
    O22 = negative_count - O12    # 词未出现但为 negative

    # 总样本数
    N_total = positive_count + negative_count

    # 边缘和
    R1 = O11 + O12  # 词出现的总次数
    R2 = O21 + O22  # 词未出现的总次数
    C1 = positive_count  # positive 总数
    C2 = negative_count  # negative 总数

    # 计算期望频数（避免除零）
    def safe_div(x, y):
        return x / y if y != 0 else 0

    E11 = safe_div(R1 * C1, N_total)
    E12 = safe_div(R1 * C2, N_total)
    E21 = safe_div(R2 * C1, N_total)
    E22 = safe_div(R2 * C2, N_total)

    # 卡方统计量：只对非零期望值求和
    chi2_val = 0
    if E11 > 0: chi2_val += ((O11 - E11)**2) / E11
    if E12 > 0: chi2_val += ((O12 - E12)**2) / E12
    if E21 > 0: chi2_val += ((O21 - E21)**2) / E21
    if E22 > 0: chi2_val += ((O22 - E22)**2) / E22

    chi_square_scores[word] = chi2_val

# 排序：卡方值降序，相同时按字母升序
sorted_words = sorted(chi_square_scores.items(), key=lambda x: (-x[1], x[0]))

# 输出前 k 个特征
for i in range(k):
    print(sorted_words[i][0])
'''

'''
def max_value(n, m, a):
    # 初始化 dp 数组
    dp = [[-float('inf')] * (m + 1) for _ in range(n + 1)]
    dp[0][0] = 0  # 初始状态

    # 前缀和数组
    prefix_sum = [0] * (n + 1)
    for i in range(1, n + 1):
        prefix_sum[i] = prefix_sum[i - 1] + a[i - 1]

    # 动态规划填充 dp 数组
    for i in range(1, n + 1):
        for j in range(1, min(i, m) + 1):
            for k in range(j - 1, i):
                # 计算当前段的和
                current_sum = prefix_sum[i] - prefix_sum[k]
                # 更新 dp 值
                dp[i][j] = max(dp[i][j], dp[k][j - 1] + current_sum * (1 + (j % 2)))

    return dp[n][m]

# 读取输入
import sys
input = sys.stdin.read
data = input().split()

idx = 0
T = int(data[idx])
idx += 1

results = []

for _ in range(T):
    n, m = int(data[idx]), int(data[idx + 1])
    idx += 2
    a = [int(data[idx + i]) for i in range(n)]
    idx += n
    results.append(max_value(n, m, a))

# 输出结果
for result in results:
    print(result)
'''
'''
import sys
import numpy as np
import ast
#from sklearn.feature_selection import mutual_info_classif

data = ast.literal_eval(sys.stdin.read().strip())
print(data)
X = np.array([row[:-1] for row in data])
y = np.array([row[-1] for row in data])
y = np.where(y == 'G', 0, 1)
#print(np.argmax(mutual_info_classif(X, y)))

def max_score(a,k):
    ans  = 0
    #dp[i]表示i位置
    dp = [0]*len(a)
    for op in range(0,k):
        for i in range(len(a)):
            for j in range(0,4):
                dp[(i+j+1)%len(a)][j] = max(dp[(i+j+1)%len(a)],dp[i]+a[(i+j+1)%len(a)])
'''
'''
n = int(input())
a = list(map(int,input().split()))
a.sort()
s = sum(a)
print(2*s-(a[0]+a[1]),end = " ")
print(2*s-(a[n-1]+a[n-2]))
'''
'''
def A(a,n):
    for ai in a:
        if ai<=n and not visit[ai]:
            visit[ai] = True
        else:
            while ai>n and ai>0:
                ai = ai//2
            while visit[ai] and ai>0:
                ai = ai//2
            if ai==0:
                print("NO")
                return
            else:
                visit[ai] = True
    for i in range(1,n+1):
        if not visit[i]:
            print("NO")
            return
    print("YES")

t = int(input())
for _ in range(0,t):
    n = int(input())
    a = list(map(int,input().split()))
    visit = [False]*(n+1)
    a.sort(reverse = True)
    A(a,n)

import collections
path = []
def dfs(graph,x,n):
    if len(path)==n:
        return
    for i in graph[x]:
        if not visit[i]:
            path.append(i)
            visit[i] = True
            dfs(graph,i,n)
            #不用回溯
            #visit[i] = False
            #path.pop()

n = int(input())
graph = collections.defaultdict(list)
for _ in range(0,n-1):
    s,t = map(int,input().split())
    graph[s].append(t)
    graph[t].append(s)
for i in range(1,n+1):
    graph[i].sort()
visit = [False]*(n+1)
path.append(1)
visit[1] = True
dfs(graph,1,n)
print(path)

'''

import sys,json
import numpy as np

data = json.loads(input())
train = np.array(data['train'],dtype=np.float64)
test = np.array(data['test'],dtype=np.float64)
mu = train.mean(axis=0, keepdims=True)
Xc = train-mu
C = Xc.T @ Xc / Xc.shape[0]

vals, vecs = np.linalg.eigh(C)             # 升序
v_max = vecs[:, -1]                        # 最大特征值对应向量
#print(v_max)
for vi in v_max:
    if vi==0:
        continue
    else:
        if vi<0:
            v_max = -v_max
        break
def build(x):
    z = (x-mu[0]).T@v_max
    x_jian = mu[0]+z*v_max
    return float(np.mean(x-x_jian)**2)

mse_list = [f"{build(x):.2f}" for x in test]
print(json.dumps(mse_list))

#{"train":[[0,0],[0,1],[1,0],[1,1]],"test":[[0.5,0.5],[1.5,1.5]]}
