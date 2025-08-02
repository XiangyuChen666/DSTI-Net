import torch
import torch.nn as nn
import torch.nn.functional as F

class CrossModalSpatialAttention(nn.Module):
    def __init__(self, channels, reduction=2):
        super().__init__()
        self.channels = channels
        self.reduced_channels = channels // reduction
        
        # 通道压缩层
        self.conv_reduce_A = nn.Conv2d(channels, self.reduced_channels, kernel_size=1)
        self.conv_reduce_B = nn.Conv2d(channels, self.reduced_channels, kernel_size=1)
        
        # 权重生成层
        self.conv_A = nn.Conv2d(self.reduced_channels, 1, kernel_size=1)
        self.conv_B = nn.Conv2d(self.reduced_channels, 1, kernel_size=1)
        
    def forward(self, A, B):
        
        X_reduced_A = F.relu(self.conv_reduce_A(A))  # (B, C_red, H, W)
        X_reduced_B = F.relu(self.conv_reduce_B(B))
        
        # 3. 生成权重
        W_A = torch.sigmoid(self.conv_A(X_reduced_A))  # (B, 1, H, W)
        W_B = torch.sigmoid(self.conv_B(X_reduced_B))  # (B, 1, H, W)
        
        # 4. 应用权重
        A_weighted = A * W_B
        B_weighted = B * W_A
        
        return A_weighted, B_weighted

class CrossModalChannelAttention(nn.Module):
    def __init__(self, channels, reduction=2):
        super().__init__()
        self.channels = channels
        reduced_channels = channels // reduction
        
        # MLP用于生成注意力（共享网络结构）
        self.mlp_A = nn.Sequential(
            nn.Linear(channels, reduced_channels),
            nn.ReLU(),
            nn.Linear(reduced_channels, channels)
        )
        self.mlp_B = nn.Sequential(
            nn.Linear(channels, reduced_channels),
            nn.ReLU(),
            nn.Linear(reduced_channels, channels)
        )
        
        # 用于模态A和B的权重生成
        self.fc_A = nn.Sequential(
            nn.Linear(channels, channels),
            nn.Sigmoid()
        )
        self.fc_B = nn.Sequential(
            nn.Linear(channels, channels),
            nn.Sigmoid()
        )

    def forward(self, A, B):
        B_size, C, H, W = A.shape
        
        # 1. 全局平均池化（GAP）
        gap_A = F.adaptive_avg_pool2d(A, 1).view(B_size, C)  # (B, C)
        gap_B = F.adaptive_avg_pool2d(B, 1).view(B_size, C)  # (B, C)

        # 2. 拼接后共享MLP建模交叉模态上下文
        feat_A = self.mlp_A(gap_A)
        feat_B = self.mlp_B(gap_B)

        # 3. 分别生成两个模态的注意力权重
        weight_A = self.fc_A(feat_A).unsqueeze(2).unsqueeze(3)  # (B, C, 1, 1)
        weight_B = self.fc_B(feat_B).unsqueeze(2).unsqueeze(3)  # (B, C, 1, 1)

        # 4. 应用权重
        A_weighted = A * (1-weight_B)
        B_weighted = B * (1-weight_A)
        
        return A_weighted, B_weighted

class spatialfusion_module(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.channels = channels
        self.spatial_att = CrossModalSpatialAttention(channels=self.channels)
        self.channel_att = CrossModalChannelAttention(channels=self.channels)
    def forward(self, feat_A, feat_B):
        spatial_A, spatial_B = self.spatial_att(feat_A,feat_B)
        channel_A, channel_B = self.channel_att(spatial_A,spatial_B)
        return channel_A+feat_A, channel_B+feat_B