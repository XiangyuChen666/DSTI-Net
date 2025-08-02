import math
import torch
from torch import nn

from einops import rearrange, repeat
from einops.layers.torch import Rearrange

# helpers

def pair(t):
    return t if isinstance(t, tuple) else (t, t)

# classes

class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, dropout = 0.):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.net(x)

class Attention(nn.Module):
    def __init__(self, dim, heads = 8, dim_head = 64, dropout = 0.):
        super().__init__()
        inner_dim = dim_head *  heads
        project_out = not (heads == 1 and dim_head == dim)

        self.heads = heads
        self.scale = dim_head ** -0.5

        self.norm = nn.LayerNorm(dim)

        self.attend = nn.Softmax(dim = -1)
        self.dropout = nn.Dropout(dropout)

        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias = False)

        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout)
        ) if project_out else nn.Identity()

    def forward(self, x):
        x = self.norm(x)

        qkv = self.to_qkv(x).chunk(3, dim = -1)
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h = self.heads), qkv)

        dots = torch.matmul(q, k.transpose(-1, -2)) * self.scale

        attn = self.attend(dots)
        attn = self.dropout(attn)

        out = torch.matmul(attn, v)
        out = rearrange(out, 'b h n d -> b n (h d)')
        return self.to_out(out)

class Transformer(nn.Module):
    def __init__(self, dim, depth, heads, dim_head, mlp_dim, dropout = 0.):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.layers = nn.ModuleList([])
        for _ in range(depth):
            self.layers.append(nn.ModuleList([
                Attention(dim, heads = heads, dim_head = dim_head, dropout = dropout),
                FeedForward(dim, mlp_dim, dropout = dropout)
            ]))

    def forward(self, x):
        for attn, ff in self.layers:
            x = attn(x) + x
            x = ff(x) + x

        return self.norm(x)


def sinusoidal_position_encoding(seq_len, dim):
    position = torch.arange(seq_len).unsqueeze(1)  # [seq_len, 1]
    div_term = torch.exp(torch.arange(0, dim, 2) * -(math.log(10000.0) / dim))  # [dim/2]

    pe = torch.zeros(seq_len, dim)
    pe[:, 0::2] = torch.sin(position * div_term)  # 偶数维度
    pe[:, 1::2] = torch.cos(position * div_term)  # 奇数维度

    pe = pe.unsqueeze(0)  # 形状变为 [1, seq_len, dim]，匹配batch维度
    return pe

class transformer_temporal(nn.Module):
    def __init__(self, *, sequence_length, feature_dim, dim, depth, heads, mlp_dim, pool='none', dim_head=128,
                 dropout=0., emb_dropout=0.):
        super().__init__()

        # 选择是否进行全局池化
        assert pool in {'mean', 'none'}, 'pool type must be either mean (mean pooling) or none (output full sequence)'

        # 如果 feature_dim 不等于 dim，需要投影特征维度
        self.feature_projection = (
            nn.Linear(feature_dim, dim) if feature_dim != dim else nn.Identity()
        )

        # 位置嵌入：根据每个 clip 中的帧数量
        # self.pos_embedding = nn.Parameter(torch.randn(1, sequence_length, dim))  # position embedding for each frame in a clip
        self.pos_embedding = sinusoidal_position_encoding(sequence_length, dim).to('cuda')
        self.dropout = nn.Dropout(emb_dropout)

        # Transformer 模块
        self.transformer = Transformer(dim, depth, heads, dim_head, mlp_dim, dropout)

        # 池化方式
        self.pool = pool

    # 正弦位置编码

    def forward(self, x):

        B, T, D = x.shape

        x = self.feature_projection(x)

        # 添加位置编码
        x = x + self.pos_embedding[:, :T, :].repeat(B, 1, 1)

        # Dropout
        x = self.dropout(x)

        # Transformer 层
        x = self.transformer(x)

        # 池化操作
        if self.pool == 'mean':
            clip = x.mean(dim=1)  # 对每个 clip 中的帧进行全局平均池化 [B, dim]
        elif self.pool == 'none':
            pass

        return x  # 返回每个 clip 的特征序列



class local_ViT(nn.Module):
    def __init__(self, *, sequence_length, feature_dim, dim, depth, heads, mlp_dim, pool='none', dim_head=128, dropout=0., emb_dropout=0.):
        super().__init__()

        # 选择是否进行全局池化
        assert pool in {'mean', 'none'}, 'pool type must be either mean (mean pooling) or none (output full sequence)'

        # 如果 feature_dim 不等于 dim，需要投影特征维度
        self.feature_projection = (
            nn.Linear(feature_dim, dim) if feature_dim != dim else nn.Identity()
        )

        # 位置嵌入：根据每个 clip 中的帧数量
        #self.pos_embedding = nn.Parameter(torch.randn(1, sequence_length, dim))  # position embedding for each frame in a clip
        self.pos_embedding = sinusoidal_position_encoding(sequence_length, dim).to('cuda')
        self.dropout = nn.Dropout(emb_dropout)

        # Transformer 模块
        self.transformer = Transformer(dim, depth, heads, dim_head, mlp_dim, dropout)

        # 池化方式
        self.pool = pool

    # 正弦位置编码

    def forward(self, x):
        """
        输入的 x 形状为 [batch_size, num_clips, frames_per_clip, feature_dim]
        """
        batch_size, num_clps, frames_per_clip, feature_dim = x.shape

        # 保存所有 clips 的特征
        clip_features = []

        # 逐个处理每个 clip
        for i in range(num_clps):
            clip = x[:, i, :, :]  # 获取当前的 clip 形状: [B, frames_per_clip, feature_dim]

            # 展平为 [B * frames_per_clip, feature_dim]
            #clip = clip.reshape(batch_size * frames_per_clip, feature_dim)

            # 特征投影
            clip = self.feature_projection(clip)

            # 添加位置编码
            clip = clip + self.pos_embedding[:, :frames_per_clip, :].repeat(batch_size, 1, 1)

            # Dropout
            clip = self.dropout(clip)

            # Transformer 层
            clip = self.transformer(clip)

            # 池化操作
            if self.pool == 'mean':
                clip = clip.mean(dim=1)  # 对每个 clip 中的帧进行全局平均池化 [B, dim]
            elif self.pool == 'none':
                pass

            # 将每个 clip 的特征保存
            clip_features.append(clip)

        # 将每个 clip 的特征拼接起来，形状为 [B, num_clips, dim]
        clip_features = torch.stack(clip_features, dim=1)

        return clip_features  # 返回每个 clip 的特征序列

# 带有分类头的Vit
class ViT_class(nn.Module):
    def __init__(self, *, num_clips, feature_dim, dim, depth, heads, mlp_dim, pool = 'none', dim_head = 128, dropout = 0., emb_dropout = 0.):
        super().__init__()

        # 选择是否进行全局池化
        assert pool in {'mean', 'none'}, 'pool type must be either mean (mean pooling) or none (output full sequence)'

        # 如果 feature_dim 不等于 dim，需要投影特征维度
        self.feature_projection = (
            nn.Linear(feature_dim, dim) if feature_dim != dim else nn.Identity()
        )

        #self.pos_embedding = nn.Parameter(torch.randn(1, num_clips, dim))
        self.pos_embedding = sinusoidal_position_encoding(num_clips, dim).to('cuda')
        self.dropout = nn.Dropout(emb_dropout)

        self.transformer = Transformer(dim, depth, heads, dim_head, mlp_dim, dropout)

        self.pool = pool
        # 二分类的分类头（binary classification head）
        self.classifier = nn.Linear(dim, 2)  # 输出2个类


    def forward(self, x):
        b, n, _ = x.shape

        x = self.feature_projection(x)
        # 加入位置编码
        x += self.pos_embedding[:, :(n), :].repeat(b, 1, 1)
        x = self.dropout(x)

        x = self.transformer(x)

        if self.pool == 'mean':
            x = x.mean(dim = 1)
        elif self.pool == 'none':
            pass
        x = self.classifier(x)

        return x


class global_vit(nn.Module):
    def __init__(self, *, num_clips, feature_dim, dim, depth, heads, mlp_dim, pool='none', dim_head=64,
                 dropout=0., emb_dropout=0.):
        super().__init__()

        # 选择是否进行全局池化
        assert pool in {'mean', 'none'}, 'pool type must be either mean (mean pooling) or none (output full sequence)'

        # 如果 feature_dim 不等于 dim，需要投影特征维度
        self.feature_projection = (
            nn.Linear(feature_dim, dim) if feature_dim != dim else nn.Identity()
        )

        self.pos_embedding = nn.Parameter(torch.randn(1, num_clips, dim))
        self.dropout = nn.Dropout(emb_dropout)

        self.transformer = Transformer(dim, depth, heads, dim_head, mlp_dim, dropout)

        self.pool = pool
        # 二分类的分类头（binary classification head）
        #self.classifier = nn.Linear(dim, 2)  # 输出2个类

    def forward(self, x):
        b, n, _ = x.shape

        x = self.feature_projection(x)
        # 加入位置编码
        x += self.pos_embedding[:, :(n)]
        x = self.dropout(x)

        x = self.transformer(x)

        if self.pool == 'mean':
            x = x.mean(dim=1)
        elif self.pool == 'none':
            pass
        #x = self.classifier(x)

        return x