import torch
import torch.nn as nn
import torch.nn.functional as F

class SelfAttention(nn.Module):
    def __init__(self, embed_dim):
        super(SelfAttention, self).__init__()
        self.embed_dim = embed_dim

        # 为 Q、K、V 各自准备一个线性映射（权重不共享）
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)

        # 最后再投影一次
        self.out_proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, x, mask=None):
        B, S, E = x.shape  # batch_size, sequence_len, embed_dim

        # 1. 线性变换得到 Q、K、V
        Q = self.q_proj(x)  # (B, S, E)
        K = self.k_proj(x)  # (B, S, E)
        V = self.v_proj(x)  # (B, S, E)

        # 2. 缩放点积注意力
        # Q @ K^T / sqrt(d_k) → (B, S, S)
        attn_scores = torch.matmul(Q, K.transpose(-2, -1)) / (E ** 0.5)

        # 3. 掩码（可选）
        if mask is not None:
            attn_scores = attn_scores.masked_fill(mask == 0, float('-inf'))

        # 4. softmax
        attn_weights = F.softmax(attn_scores, dim=-1)

        # 5. 加权 V → (B, S, E)
        attn_out = torch.matmul(attn_weights, V)

        # 6. 最后再线性映射一次
        out = self.out_proj(attn_out)
        return out


# === 测试 ===
if __name__ == "__main__":
    sa = SelfAttention(embed_dim=64)
    x = torch.randn(2, 10, 64)  # batch=2, seq_len=10, embed=64
    out = sa(x)
    print(out.shape)            # 期望 torch.Size([2, 10, 64])