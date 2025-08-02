import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from model.temporal_module.transformer_mamba import Multi_scale_temporal
from .Config.MST_Config import mst_config
from .resnet import InitialStem,BasicBlock,Bottleneck,ResNet

class CrossModalAttention(nn.Module):
    def __init__(self, in_channels=64, reduced_channels=16):
        super(CrossModalAttention, self).__init__()
        # 降低通道维度以减少计算量
        self.query_conv = nn.Conv2d(in_channels, reduced_channels, kernel_size=1)
        self.key_conv = nn.Conv2d(in_channels, reduced_channels, kernel_size=1)
        self.value_conv = nn.Conv2d(in_channels, in_channels, kernel_size=1)

        # 输出层
        self.out_conv = nn.Conv2d(in_channels, in_channels, kernel_size=1)
        self.gamma = nn.Parameter(torch.zeros(1))  # 可学习的权重参数

    def forward(self, modal_a, modal_b):
        """
        Args:
            modal_a: 模态A的特征图 (batch_size, C=64, H=56, W=56)
            modal_b: 模态B的特征图 (batch_size, C=64, H=56, W=56)
        Returns:
            enhanced_modal_b: 增强后的模态B特征图 (batch_size, C=64, H=56, W=56)
        """
        batch_size, C, H, W = modal_a.size()

        # 1. 线性变换
        query = self.query_conv(modal_a)  # (batch, reduced_channels, H, W)
        key = self.key_conv(modal_b)  # (batch, reduced_channels, H, W)
        value = self.value_conv(modal_b)  # (batch, C, H, W)

        # 2. 展平为二维特征图 (batch, channels, H*W)
        query_flat = query.view(batch_size, -1, H * W).permute(0, 2, 1)  # (batch, H*W, reduced_channels)
        key_flat = key.view(batch_size, -1, H * W)  # (batch, reduced_channels, H*W)
        value_flat = value.view(batch_size, -1, H * W)  # (batch, C, H*W)

        # 3. 计算注意力分数 (batch, H*W, H*W)
        attention_scores = torch.bmm(query_flat, key_flat)
        attention_weights = F.softmax(attention_scores, dim=-1)  # (batch, H*W, H*W)

        # 4. 加权求和 (batch, C, H*W)
        attended_features = torch.bmm(value_flat, attention_weights.permute(0, 2, 1))
        attended_features = attended_features.view(batch_size, C, H, W)  # (batch, C, H, W)

        # 5. 残差连接
        enhanced_modal_b = self.gamma * attended_features + modal_b
        return enhanced_modal_b

class SpatialGuideGate(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        # 生成 1 通道空间注意力
        self.conv_attn = nn.Sequential(
            nn.Conv2d(in_channels, in_channels//2, kernel_size=3, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels//2, 1, kernel_size=1, bias=False),
            nn.Sigmoid()
        )

    def forward(self, featA, featB):
        # featA 用于生成注意力
        attn_map = self.conv_attn(featA)        # [B,1,H,W]
        B_guided = featB * attn_map + featB           # 广播相乘
        return B_guided

class dualbranch_spatial_fusion(nn.Module):
    def __init__(self, block, layers, zero_init_residual=False):
        super(dualbranch_spatial_fusion, self).__init__()
        self.in_planes = 64
        # 封装初始 stem 模块
        self.us_stem = InitialStem(in_channels=3, out_channels=64)
        self.ceus_stem = InitialStem(in_channels=3, out_channels=64)
        self.fusion = SpatialGuideGate(in_channels=64)
        # 四个阶段，每个阶段由多个 block 组成
        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)

        # 全局平均池化和全连接分类层
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        # self.fc = nn.Linear(512 * block.expansion, num_classes)

        # 权重初始化
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

        # 可选：零初始化残差分支的最后一个 BN
        if zero_init_residual:
            for m in self.modules():
                if isinstance(m, Bottleneck):
                    nn.init.constant_(m.bn3.weight, 0)
                elif isinstance(m, BasicBlock):
                    nn.init.constant_(m.bn2.weight, 0)

    def _make_layer(self, block, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or self.in_planes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.in_planes, planes * block.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * block.expansion),
            )

        layers = []
        layers.append(block(self.in_planes, planes, stride, downsample))
        self.in_planes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.in_planes, planes))
        return nn.Sequential(*layers)

    def forward(self, x1,x2):
        B, T, C, H, W = x1.size()
        x1 = x1.view(B*T, C, H, W)
        x2 = x2.view(B*T, C, H, W)
        us_midfeature = self.us_stem(x1)
        ceus_midfeature = self.ceus_stem(x2)
        fusion_feature = self.fusion(us_midfeature, ceus_midfeature)
        fusion_feature = self.layer1(fusion_feature)
        fusion_feature = self.layer2(fusion_feature)
        fusion_feature = self.layer3(fusion_feature)
        fusion_feature = self.layer4(fusion_feature)
        fusion_feature = self.avgpool(fusion_feature)
        fusion_feature = torch.flatten(fusion_feature, 1)
        fusion_feature = fusion_feature.view(B, T, -1)
        # x = self.fc(x)
        return fusion_feature

class MCTTM(nn.Module):
    def __init__(self, zero_init_residual=False):
        super(MCTTM, self).__init__()
        self.us_branch = ResNet(BasicBlock, [3,4,6,3], zero_init_residual)
        self.us_temporal = Multi_scale_temporal(**mst_config)
        self.ceus_branch = dualbranch_spatial_fusion(BasicBlock, [3,4,6,3], zero_init_residual)
        self.ceus_temporal = Multi_scale_temporal(**mst_config)
        self.cls = nn.Linear(1024,1)
    def forward(self, x1, x2):
        us_spatial = self.us_branch(x1)
        us_ST = self.us_temporal(us_spatial)
        ceus_spatial = self.ceus_branch(x1, x2)
        ceus_ST = self.ceus_temporal(ceus_spatial)
        fusion = torch.cat((us_ST, ceus_ST), dim=1)
        #ceus_ST = ceus_ST.mean(dim=1)
        out = self.cls(fusion)
        return out




