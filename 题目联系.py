'''
def count_factors(x, factor):
    count = 0
    while x % factor == 0:
        count += 1
        x //= factor
    return count


def solve(n, k, arr):
    # 计算每个元素因子2和因子5的数量
    twos = [0] * n
    fives = [0] * n
    for i in range(n):
        twos[i] = count_factors(arr[i], 2)
        fives[i] = count_factors(arr[i], 5)

    # 计算前缀和
    prefix_twos = [0] * (n + 1)
    prefix_fives = [0] * (n + 1)
    for i in range(1, n + 1):
        prefix_twos[i] = prefix_twos[i - 1] + twos[i - 1]
        prefix_fives[i] = prefix_fives[i - 1] + fives[i - 1]

    # 计算删除区间后的末尾零的数量
    # 用滑动窗口的方式计算所有删除方案
    count = 0
    for left in range(n):
        for right in range(left, n):
            remaining_twos = prefix_twos[left] + (prefix_twos[n] - prefix_twos[right + 1])
            remaining_fives = prefix_fives[left] + (prefix_fives[n] - prefix_fives[right + 1])
            # 判断是否末尾零个数大于等于k
            if min(remaining_twos, remaining_fives) >= k:
                count += 1

    return count


# 示例使用
n = 5  # 数组大小
k = 2  # 至少k个末尾零
arr = [2,5,3,4,20]  # 输入数组

print(solve(n, k, arr))  # 输出不同的删除方案数量



n,k,a,b = map(int,input().split())
X = list(map(int,input().split()))
Y = list(map(int,input().split()))

ans = 0
for right in range(0,n):
    left = right-k+1
    if left<0:
        continue
    if min(X[left:right+1])>=a and min(Y[left:right+1])>=b:
        ans = ans+1
print(ans)
'''

import sys
n,m = map(int,input().split())
alist = list(map(int,input().split()))
for i in range(0,m):
    l,r,h = map(int,input().split())
    for j in range(l-1,r):
        alist[j] = alist[j]-h
        if alist[j]<=0:
            print(i+1)
            sys.exit(0)



