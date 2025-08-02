import math
import torch
from einops import rearrange
from torch import nn
from .mamba_temporal import bimamba_temporal
from torch.nn import functional as F

from .transformer import Transformer


class SHAttention(nn.Module):
    def __init__(self, dim, dim_head=512, dropout=0., k=4):
        super().__init__()
        self.dim = dim
        self.dim_head = dim_head
        self.inner_dim = dim_head
        self.scale = dim_head ** -0.5
        self.topk = k

        self.norm = nn.LayerNorm(dim)

        self.attend = nn.Softmax(dim=-1)
        self.dropout = nn.Dropout(dropout)

        # QKV linear projection
        self.to_qkv = nn.Linear(dim, self.inner_dim * 3, bias=False)

        # Output projection
        self.to_out = nn.Linear(self.inner_dim, dim)
        self.out_dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = self.norm(x)

        # Generate QKV
        q, k, v = self.to_qkv(x).chunk(3, dim=-1)

        # Scaled Dot-Product Attention
        dots = torch.matmul(q, k.transpose(-1, -2)) * self.scale  # [B, N, N]
        attn = self.attend(dots)
        attn = self.dropout(attn)

        # 取每个 token 对其他 token 的注意力，并取平均或选 top-k
        # 这里我们先对 head 维度进行压缩（原本是 multi-head，现在只有 1 个）
        attn_scores = attn.mean(dim=1)  # 或者可以不用 mean，直接使用 attn: [B, N, N]
        avg_scores = attn_scores.mean(dim=0)
        # 提取每个 token 的 top-k 注意力得分和索引
        topk_scores, topk_indices = torch.topk(avg_scores, k=self.topk, dim=-1)

        return avg_scores, topk_indices

class MultiGatingFusion(nn.Module):
    def __init__(self, D, K):
        super().__init__()
        self.gate_proj = nn.Linear(D * K, K)  # 将拼接后的特征映射为K个权重
        self.K = K
        self.D = D

    def forward(self, outputs):
        # outputs: List of K tensors, each (B, T, D)
        x = torch.stack(outputs, dim=-1)  # (B, T, D, K)
        B, T, D, K = x.shape

        # Flatten D and K → (B*T, D*K)
        x_flat = x.view(B * T, D * K)

        # Compute gate weights
        gate_logits = self.gate_proj(x_flat)  # (B*T, K)
        gate_weights = F.softmax(gate_logits, dim=-1)  # Softmax over K

        # Reshape back to (B, T, 1, K)
        gate_weights = gate_weights.view(B, T, 1, K)

        # Weighted sum over K branches
        final_output = torch.matmul(x, gate_weights.transpose(2,3)).squeeze(-1)  # (B, T, D)

        return final_output

class Topkbimamba(nn.Module):
    def __init__(self, seq_len, dim = 512, k = 2):
        super().__init__()
        self.seq_len = seq_len
        self.dim = dim
        self.bimambas_top = nn.ModuleList([
            bimamba_temporal() for _ in range(k)
        ])
        self.bimambas_rest = nn.ModuleList([
            bimamba_temporal() for _ in range(k)
        ])
        self.fusion = MultiGatingFusion(self.dim, k)
    def forward(self, x, topk_indices=None):
        B, T, D = x.shape
        outputs = []
        if topk_indices is not None:
            for idx, k in enumerate(topk_indices):
                if k == 0:
                    output = self.bimambas_top[idx](x)
                elif k == self.seq_len - 1:
                    output = self.bimambas_rest[idx](x)
                else:
                    # for k in topk_indices:
                    front_k = x[:, :k, :]  # 前 k 个时刻 → (B, k, D)
                    back_t_minus_k = x[:, k:, :]  # 剩下的 T-k 个时刻 → (B, T-k, D)

                    # 分别应用 BiMamba
                    out_topk = self.bimambas_top[idx](front_k)  # shape: (B, k, D)
                    out_non_topk = self.bimambas_rest[idx](back_t_minus_k)  # shape: (B, T-k, D)

                    output = torch.cat((out_topk, out_non_topk), dim=1)

                outputs.append(output)
        else:
            outputs = x
        outputs = self.fusion(outputs)
        return outputs

def sinusoidal_position_encoding(seq_len, dim):
    position = torch.arange(seq_len).unsqueeze(1)  # [seq_len, 1]
    div_term = torch.exp(torch.arange(0, dim, 2) * -(math.log(10000.0) / dim))  # [dim/2]

    pe = torch.zeros(seq_len, dim)
    pe[:, 0::2] = torch.sin(position * div_term)  
    pe[:, 1::2] = torch.cos(position * div_term)  

    pe = pe.unsqueeze(0)  
    return pe

class Ttopkbimamba(nn.Module):
    def __init__(self, seq_length, feature_dim, embedding_dim, T_depth, M_depth, heads, dim_head, mlp_dim, pool_type,
                 fusion, final_pool='mean', dropout=0., k = 2):
        super().__init__()
        assert fusion in ['add', 'concat']
        self.fusion = fusion
        if self.fusion == 'concat':
            self.out_proj = nn.Linear(embedding_dim * 3, embedding_dim)
        # 如果 feature_dim 不等于 dim，需要投影特征维度
        self.feature_projection = (
            nn.Linear(feature_dim, embedding_dim) if feature_dim != embedding_dim else nn.Identity()
        )
        self.final_pool = final_pool
        self.topk = k
        # self.pos_embedding = nn.Parameter(torch.randn(1, sequence_length, dim))  # position embedding for each frame in a clip
        # self.pos_embedding = sinusoidal_position_encoding(seq_length, embedding_dim)
        self.register_buffer('pos_embedding', sinusoidal_position_encoding(seq_length, embedding_dim))
        self.transformer_block = Transformer(dim=embedding_dim, depth=T_depth, heads=heads, dim_head=dim_head,
                                             mlp_dim=mlp_dim, dropout=dropout)
        self.mamba_block = bimamba_temporal(dim=embedding_dim, embed_dim=embedding_dim, depth=M_depth,
                                          final_pool_type=pool_type)

        self.topkbimambas = Topkbimamba(seq_len=seq_length, dim=embedding_dim, k=k)
    def forward(self, x):

        x = self.feature_projection(x)
        B, T, D = x.shape
        x = x + self.pos_embedding[:, :T, :]
        x_t,attn_weights= self.transformer_block(x)
        topk_scores, topk_indices = torch.topk(attn_weights, k=self.topk, dim=-1)
        x_m = self.mamba_block(x)
        x_topk = self.topkbimambas(x, topk_indices=topk_indices)

        if self.fusion == 'concat':
            out = torch.cat((x_t, x_m, x_topk), dim=-1)
            out = self.out_proj(out)
        if self.fusion == 'add':
            out = x_t + x_m + x_topk
        if self.final_pool == 'mean':
            out = out.mean(dim=1)
        return out

# 交叉加自注意力机制

class CTtopkbimamba(nn.Module):
    def __init__(self, seq_length, feature_dim, embedding_dim, T_depth, M_depth, heads, dim_head, mlp_dim, pool_type,
                 fusion, final_pool='mean', dropout=0., k = 2):
        super().__init__()
        assert fusion in ['add', 'concat']
        self.fusion = fusion
        if self.fusion == 'concat':
            self.out_proj = nn.Linear(embedding_dim * 3, embedding_dim)
        # 如果 feature_dim 不等于 dim，需要投影特征维度
        self.feature_projection = (
            nn.Linear(feature_dim, embedding_dim) if feature_dim != embedding_dim else nn.Identity()
        )
        self.final_pool = final_pool
        self.topk = k
        # self.pos_embedding = nn.Parameter(torch.randn(1, sequence_length, dim))  # position embedding for each frame in a clip
        # self.pos_embedding = sinusoidal_position_encoding(seq_length, embedding_dim)
        self.register_buffer('pos_embedding', sinusoidal_position_encoding(seq_length, embedding_dim))
        self.transformer_block = Transformer(dim=embedding_dim, depth=T_depth, heads=heads, dim_head=dim_head,
                                             mlp_dim=mlp_dim, dropout=dropout)
        self.mamba_block = bimamba_temporal(dim=embedding_dim, embed_dim=embedding_dim, depth=M_depth,
                                          final_pool_type=pool_type)

        self.topkbimambas = Topkbimamba(seq_len=seq_length, dim=embedding_dim, k=k)
    def forward(self, x, cattenscore):

        x = self.feature_projection(x)
        B, T, D = x.shape
        x = x + self.pos_embedding[:, :T, :]
        x_t,attn_weights= self.transformer_block(x)
        if cattenscore is not None:
            over_score = attn_weights+cattenscore
        topk_scores, topk_indices = torch.topk(over_score, k=self.topk, dim=-1)
        x_m = self.mamba_block(x)
        x_topk = self.topkbimambas(x, topk_indices=topk_indices)

        if self.fusion == 'concat':
            out = torch.cat((x_t, x_m, x_topk), dim=-1)
            out = self.out_proj(out)
        if self.fusion == 'add':
            out = x_t + x_m + x_topk
        if self.final_pool == 'mean':
            out = out.mean(dim=1)
        return out,cattenscore,attn_weights,over_score,topk_indices

