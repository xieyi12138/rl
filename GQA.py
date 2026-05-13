import torch
import torch.nn as nn
import torch.nn.functional as F

class GroupedQueryAttention(nn.Module):
    def __init__(self,embed_dim: int, num_heads: int, num_groups: int):
        super(GroupedQueryAttention, self).__init__()
        self.embed_dim  = embed_dim
        self.num_heads  = num_heads         # 查询头数
        self.num_groups = num_groups        # 分组数
        self.head_dim   = embed_dim // num_heads
        self.kv_heads   = num_groups        # 每组 1 个 K/V head
        self.q_heads    = num_heads
        # 线性映射：Q 保持 num_heads 个，K/V 只保留 num_groups 个
        self.q_proj = nn.Linear(embed_dim, embed_dim)                    # (B,S,E) → (B,S,E)
        self.k_proj = nn.Linear(embed_dim, self.kv_heads * self.head_dim)
        self.v_proj = nn.Linear(embed_dim, self.kv_heads * self.head_dim)
        # 最终输出映射
        self.out_proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, x: torch.Tensor, mask=None):
        B, S, E = x.shape
        # 1. 线性映射
        Q = self.q_proj(x)                                   # (B,S,E)
        K = self.k_proj(x)                                   # (B,S, kv_heads*head_dim)
        V = self.v_proj(x)                                   # (B,S, kv_heads*head_dim)
        # 2. reshape + transpose：把 Q 拆成 num_heads 个头
        Q = Q.view(B, S, self.q_heads, self.head_dim).transpose(1, 2)
        #    → (B, num_heads, S, head_dim)
        # 3. reshape + transpose：把 K/V 拆成 kv_heads 个头
        K = K.view(B, S, self.kv_heads, self.head_dim).transpose(1, 2)
        V = V.view(B, S, self.kv_heads, self.head_dim).transpose(1, 2)
        #    → (B, kv_heads, S, head_dim)
         # 4. 如果 kv_heads < num_heads，需要把 K/V 重复到 num_heads
        #    repeat_kv 把 (B, kv_heads, S, d) → (B, num_heads, S, d),在维度1上进行复制
        if self.kv_heads < self.num_heads:
            K = K.repeat_interleave(self.q_heads // self.kv_heads, dim=1)
            V = V.repeat_interleave(self.q_heads // self.kv_heads, dim=1)
        # 5. 计算缩放点积注意力
        scores = torch.matmul(Q, K.transpose(-2, -1)) / (self.head_dim ** 0.5)
        #    → (B, num_heads, S, S)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))
        attn_weights = F.softmax(scores, dim=-1)
        attn_out = torch.matmul(attn_weights, V)
        #    → (B, num_heads, S, head_dim)
        # 6. 拼接多头
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, S, E)
        # 7. 最终线性映射
        out = self.out_proj(attn_out)
        return out


# === 测试 ===
if __name__ == "__main__":
    gqa = GroupedQueryAttention(embed_dim=64, num_heads=8, num_groups=2)
    x = torch.randn(2, 10, 64)
    out = gqa(x)
    print(out.shape)  # torch.Size([2, 10, 64])