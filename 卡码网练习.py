'''
n = int(input())

for _ in range(0,n):
    word = list(map(str,input().split()))
    ans = []
    for w in word:
        ans.append(w[0].upper())
    print(word)
    print(''.join(ans))
'''


#定义链表节点
class ListNode:
    def __init__(self, val = 0, next = None):
        self.val = val
        self.next = next

def printLinkedList(head):
    cur = head
    while cur:
        print(cur.val, end = ' ')
        cur = cur.next
    print()

class Solution:
    def buildTree(self, postorder, inorder):
        if not postorder:
            return None

        index = {val: i for i, val in enumerate(inorder)}
        n = len(postorder)

        def build(pl, pr, il, ir):
            if pl > pr or il > ir:
                return None

            root_val = postorder[pr]
            root = TreeNode(root_val)
            pos = index[root_val]

            left_size = pos - il
            root.left  = build(pl, pl + left_size - 1, il, pos - 1)
            root.right = build(pl + left_size, pr - 1, pos + 1, ir)
            return root

        return build(0, n - 1, 0, n - 1)
if __name__ == "__main__":
    while True:
        try:
            # 输入5 1 2 3 4 5，表示链表有5个节点，值分别为1 2 3 4 5
            n, *nums = map(int, input().split())
        except:
            break

        if n==0:
            print("list is empty")
            break
        dummyHead = ListNode(0) # 这里定义的头结点 是一个虚拟头结点，而不是真正的链表头结点
        cur = dummyHead
        for i in range(n): # 开始构造节点
            cur.next = ListNode(nums[i])
            cur = cur.next
        printLinkedList(dummyHead.next) # 打印链表
        print(nums)
        printLinkedList(Solution.buildTree(dummyHead.next))
        #printLinkedList(reverseList(dummyHead.next)) # 打印翻转后的链表

'''
class Node:
    def __init__(self, val):
        self.val = val
        self.left = None
        self.right = None

def preorder(root):
    if not root:
        return
    result.append(root.val)
    preorder(root.left)
    preorder(root.right)


def inorder(root):
    if not root:
        return
    inorder(root.left)
    result.append(root.val)
    inorder(root.right)


def postorder(root):
    if not root:
        return
    postorder(root.left)
    postorder(root.right)
    result.append(root.val)


n = int(input())
nodes = [None] * (n + 1)

for i in range(n):
    line = input().split()
    val, left, right = line[0], int(line[1]), int(line[2])
    if not nodes[i+1]:
        node = Node(val)
        nodes[i + 1] = node
    else:
        # 更新val
        nodes[i + 1].val = val
    if left != 0:
        # 创建一个node,放入nodes列表
        node_left = Node('x')
        nodes[left] = node_left
        nodes[i + 1].left = node_left
    if right != 0:
        node_right = Node('x')
        nodes[right] = node_right
        nodes[i + 1].right = node_right
root = nodes[1]
result = []
preorder(root)
pre = ''.join(result)
result = []
inorder(root)
ino = ''.join(result)
result = []
postorder(root)
post = ''.join(result)
print(pre)
print(ino)
print(post)
'''