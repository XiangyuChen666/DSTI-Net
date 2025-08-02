import math
import torch
from torch import nn
from model.Vit import Transformer
from model.temporal_module.mamba_temporal import mamba_temporal
import torch.nn.functional as F

def sinusoidal_position_encoding(seq_len, dim):
    position = torch.arange(seq_len).unsqueeze(1)  # [seq_len, 1]
    div_term = torch.exp(torch.arange(0, dim, 2) * -(math.log(10000.0) / dim))  # [dim/2]

    pe = torch.zeros(seq_len, dim)
    pe[:, 0::2] = torch.sin(position * div_term)  # 偶数维度
    pe[:, 1::2] = torch.cos(position * div_term)  # 奇数维度

    pe = pe.unsqueeze(0)  # 形状变为 [1, seq_len, dim]，匹配batch维度
    return pe


class Transformer_parallel_Mamba(nn.Module):
    def __init__(self, seq_length, feature_dim, embedding_dim, T_depth, M_depth, heads, dim_head, mlp_dim,  pool_type, fusion, final_pool='mean',dropout=0.):
        super().__init__()
        assert fusion in ['add', 'concat']
        self.fusion = fusion
        if self.fusion == 'concat':
            self.out_proj = nn.Linear(embedding_dim * 2, embedding_dim)
        # 如果 feature_dim 不等于 dim，需要投影特征维度
        self.feature_projection = (
            nn.Linear(feature_dim, embedding_dim) if feature_dim != embedding_dim else nn.Identity()
        )
        self.final_pool = final_pool

        # self.pos_embedding = nn.Parameter(torch.randn(1, sequence_length, dim))  # position embedding for each frame in a clip
        #self.pos_embedding = sinusoidal_position_encoding(seq_length, embedding_dim)
        self.register_buffer('pos_embedding', sinusoidal_position_encoding(seq_length, embedding_dim))
        self.transformer_block = Transformer(dim=embedding_dim, depth=T_depth, heads=heads, dim_head=dim_head, mlp_dim=mlp_dim, dropout=dropout)
        self.mamba_block = mamba_temporal(dim=embedding_dim, embed_dim=embedding_dim, depth=M_depth, final_pool_type=pool_type)
    def forward(self, x):

        x = self.feature_projection(x)
        B, T, D = x.shape
        x = x + self.pos_embedding[:, :T , :]
        x_t = self.transformer_block(x)
        x_m = self.mamba_block(x)
        if self.fusion == 'concat':
            out = torch.cat((x_t, x_m), dim=-1)
            out = self.out_proj(out)
        if self.fusion == 'add':
            out = x_t + x_m
        if self.final_pool == 'mean':
            out = out.mean(dim=1)
        return out

class Multi_scale_temporal(nn.Module):
    def __init__(self, seq_length, feature_dim, embedding_dim, T_depth, M_depth, heads, dim_head, mlp_dim,  pool_type, fusion, dropout=0.):
        super().__init__()
        self.seq_len = seq_length
        self.branches = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(in_channels=feature_dim, out_channels=feature_dim, kernel_size=3, stride=stride, padding=1),
                nn.ReLU()
            ) for stride in [1, 2, 4]
        ])
        self.scale1 = Transformer_parallel_Mamba(seq_length, feature_dim, embedding_dim, T_depth, M_depth,
                                                 heads, dim_head, mlp_dim, pool_type, fusion, dropout)
        self.scale2 = Transformer_parallel_Mamba(seq_length//2, feature_dim, embedding_dim, T_depth, M_depth,
                                                 heads, dim_head, mlp_dim, pool_type, fusion, dropout)
        self.scale3 = Transformer_parallel_Mamba(seq_length//4, feature_dim, embedding_dim, T_depth, M_depth,
                                                 heads, dim_head, mlp_dim, pool_type, fusion, dropout)
        self.out_proj = nn.Linear(embedding_dim * 3, embedding_dim)

    def upsample(self, x):
        #B, T_prime, D = x.shape
        x = x.transpose(1, 2)  # (B, D, T')
        x_up = F.interpolate(x, self.seq_len, mode='linear')  # (B, D, T)
        return x_up.transpose(1, 2)  # (B, T, D)

    def forward(self, x):
        mid_outputs = []
        for branch in self.branches:
            out = x.transpose(1, 2)
            out = branch(out)
            out = out.transpose(1, 2)
            mid_outputs.append(out)
        scale1 = self.scale1(mid_outputs[0])
        scale2 = self.scale2(mid_outputs[1])
        #scale2 = self.upsample(scale2)
        scale3 = self.scale3(mid_outputs[2])
        scale1 = scale1.mean(dim=1)
        scale2 = scale2.mean(dim=1)
        scale3 = scale3.mean(dim=1)
        #scale3 = self.upsample(scale3)
        out = torch.cat((scale1, scale2, scale3), dim=-1)
        out = self.out_proj(out)
        return out


