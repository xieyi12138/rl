import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiQueryAttention(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int):
        super().__init__()
        assert embed_dim % num_heads == 0
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim  = embed_dim // num_heads

        # 1 个 K 头 + 1 个 V 头
        self.kv_heads  = 1
        # 线性映射
        self.q_proj = nn.Linear(embed_dim, embed_dim)                   # (B,S,E) → (B,S,E)
        self.k_proj = nn.Linear(embed_dim, self.head_dim)               # 仅 1 个 K 头
        self.v_proj = nn.Linear(embed_dim, self.head_dim)               # 仅 1 个 V 头
        self.out_proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, x: torch.Tensor, mask=None):
        B, S, E = x.shape
        # 1. 线性映射
        Q = self.q_proj(x)                                  # (B,S,E)
        K = self.k_proj(x)                                  # (B,S,head_dim)
        V = self.v_proj(x)                                  # (B,S,head_dim)

        # 2. reshape & transpose Q → (B, num_heads, S, head_dim)
        Q = Q.view(B, S, self.num_heads, self.head_dim).transpose(1, 2)

        # 3. reshape & transpose K/V → (B, 1, S, head_dim)
        K = K.view(B, S, 1, self.head_dim).transpose(1, 2)
        V = V.view(B, S, 1, self.head_dim).transpose(1, 2)

        # 4. 复制到所有 query 头
        K = K.expand(-1, self.num_heads, -1, -1)            # (B, num_heads, S, head_dim)
        V = V.expand(-1, self.num_heads, -1, -1)

        # 5. 缩放点积注意力
        attn_scores = torch.matmul(Q, K.transpose(-2, -1)) / (self.head_dim ** 0.5)
        if mask is not None:
            attn_scores = attn_scores.masked_fill(mask == 0, float('-inf'))
        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_out = torch.matmul(attn_weights, V)            # (B, num_heads, S, head_dim)
        # 6. 拼接多头
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, S, E)
        # 7. 最终映射
        out = self.out_proj(attn_out)
        return out


# === 测试 ===
if __name__ == "__main__":
    mqa = MultiQueryAttention(embed_dim=64, num_heads=8)
    x = torch.randn(2, 10, 64)
    out = mqa(x)
    print(out.shape)  # torch.Size([2, 10, 64])