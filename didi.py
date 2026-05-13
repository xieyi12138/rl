import sys
import heapq
'''
n,m,x = map(int,input().split())
a = list(map(int,input().split()))
b = list(map(int,input().split()))

deadline_count = [0]*(n+2)
for day in b:
    deadline_count[day] += 1
heap = []
res = 0
for i in range(1,n+1):
    for _ in range(x):
        heapq.heappush(heap,a[i-1])
    cnt = deadline_count[i]
    take = cnt
    for _ in range(take):
            res = res+heapq.heappop(heap)
print(res)

from collections import defaultdict
n = int(input())
nums = list(map(int,input().split()))
prefix = [0]*(n+1)
for i in range(1,n+1):
    prefix[i] = prefix[i-1]+nums[i-1]
count = defaultdict(int)
count[0] = 1
res = 0
for i in range(1,n+1):
    target = prefix[i]-i
    res = res+count[target]
    count[target] = count[target]+1
print(res)
'''
import sys

#n,q = map(int,input().split())
#a = list(map(int,input().split()))
n = 7
q = 1
a = [5,9,3,8,2,10,3]
x,y = 2,3
a.sort()
for _ in range(q):
    x,y = map(int,input().split())
    cnt1 = set()
    cnt2 = set()
    b1 = n//x
    b2 = n//y
    for i in range(1,b1+1):
        cnt1.add(i*x)
    for i in range(1,b2+1):
        cnt2.add(i*y)
    remove_list = []
    for c in cnt1:
        if c in cnt2:
            remove_list.append(c)
    for c in remove_list:
        cnt1.remove(c)
        cnt2.remove(c)
    max_ = 0
    min_ = 0
    for i in range(0,len(cnt1)):
        max_ = max_+a[n-1-i]
    for i in range(0,len(cnt2)):
        min_ = min_+a[i]
    print(max_-min_)