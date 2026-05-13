import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiHeadAttention(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int):
        super(MultiHeadAttention, self).__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads   # 每个注意力头的维度
        # 为 Q、K、V 各自准备一个线性映射（权重不共享）
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        # 多头合并后再做一次线性映射
        self.out_proj = nn.Linear(embed_dim, embed_dim)
    #x: torch.Tensor,mask: torch.Tensor
    def forward(self, x, mask = None):
        B, S, E = x.shape  # batch_size, sequence_len, embed_dim
        # 1. 把 (B, S, E) 拆成 (B, S, num_heads, head_dim) → (B, num_heads, S, head_dim)
        Q = self.q_proj(x).view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.k_proj(x).view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.v_proj(x).view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
        # 2 计算缩放点积注意力
        #K.transpose(-2, -1)把最后两个维度交换，其实就是转置
        attn_scores = torch.matmul(Q, K.transpose(-2, -1)) / (self.head_dim ** 0.5)

        # 3. 如果有掩码（如 causal mask），先应用掩码再 softmax
        if mask is not None:
            attn_scores = attn_scores.masked_fill(mask == 0, float('-inf'))
        # 4. softmax 得到注意力权重
        attn_weights = F.softmax(attn_scores, dim=-1)
        # 5. 用注意力权重加权 V → (B, num_heads, S, head_dim)
        attn_out = torch.matmul(attn_weights, V)

        # 6. 把多头结果合并回原始维度
        #.contiguous()是用来返回内存连续的张量
        #(B, num_heads, S, head_dim)→(B, S, num_heads, head_dim)→(B, S, embed_dim)
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, S, E)

        # 7. 最后再过一次线性映射
        out = self.out_proj(attn_out)
        return out


# === 测试 ===
if __name__ == "__main__":
    mha = MultiHeadAttention(embed_dim=64, num_heads=8)
    x = torch.randn(2, 10, 64)   # batch=2, seq_len=10, embed=64
    out = mha(x)
    print(out.shape)             # 期望输出 torch.Size([2, 10, 64])