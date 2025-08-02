import torch
from torch import nn
from model.temporal_module.mamba_temporal import mamba_temporal
from model.MCTTM.resnet import resnet34
from model.temporal_module.transformer_mamba import Transformer_parallel_Mamba
from model.MCTTM.Config.MST_Config import mst_config
from model.MCTTM.Config.MST_Config import TE_config
from model.Vit import Transformer
from model.temporal_module.TopkBimamba import CTtopkbimamba, Ttopkbimamba
from model.MCTTM.Config.MST_Config import Ttopkbimamba_config
from torch.nn import functional as F
from .dualbranch_resnet import Dual_resnet34, Dual_resnet34_nospatial,resnet34

class CrossAttentionScore(nn.Module):
    def __init__(self, dim=512, heads=8, dropout=0.1):
        super().__init__()
        self.heads = heads
        self.dim = dim
        self.head_dim = dim // heads
        assert self.head_dim * heads == dim, "dim must be divisible by heads"

        self.scale = self.head_dim ** -0.5

        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)

        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(dim)

    def forward(self, query_modality, key_value_modality):
        """
        query_modality: Tensor, shape [B, N, D]
        key_value_modality: Tensor, shape [B, N, D]
        """
        B, N, D = query_modality.shape

        # Project to Q, K, V
        Q = self.q_proj(query_modality)  # [B, N, D]
        K = self.k_proj(key_value_modality)
        V = self.v_proj(key_value_modality)

        # Reshape for multi-head attention
        Q = Q.view(B, N, self.heads, self.head_dim).transpose(1, 2)  # [B, h, N, d_k]
        K = K.view(B, N, self.heads, self.head_dim).transpose(1, 2)
        V = V.view(B, N, self.heads, self.head_dim).transpose(1, 2)

        # Compute attention
        attn_scores = (Q @ K.transpose(-2, -1)) * self.scale  # [B, h, N, N]
        attn_weights = F.softmax(attn_scores, dim=-1)

        attn_weights = attn_weights.mean(dim=1)
        attn_weights = attn_weights.sum(dim=1)
        attn_weights = attn_weights.mean(dim=0)
        #topk_scores, topk_indices = torch.topk(attn_weights, k=self.topk, dim=-1)
        """attn_weights = self.dropout(attn_weights)

        attn_output = attn_weights @ V  # [B, h, N, d_k]
        attn_output = attn_output.transpose(1, 2).contiguous().view(B, N, D)

        out = self.out_proj(attn_output)  # [B, N, D]
        out = self.norm(out + query_modality)  # residual + norm"""

        return attn_weights



class dual_resnet_CTtopkBimamba(nn.Module):
    def __init__(self, num_classes=1):
        super().__init__()
        self.us_feature = resnet34()
        self.ceus_feature = resnet34()
        self.us_temporal = CTtopkbimamba(**Ttopkbimamba_config)
        self.ceus_temporal = CTtopkbimamba(**Ttopkbimamba_config)
        self.ceus_att_us = CrossAttentionScore()
        self.us_att_ceus = CrossAttentionScore()
        self.fc = nn.Linear(1024,num_classes)
    def forward(self, x1, x2):
        x1 = self.us_feature(x1)
        x2 = self.ceus_feature(x2)
        qus_score = self.us_att_ceus(x1, x2)
        qceus_score = self.ceus_att_us(x2, x1)
        x1 = self.us_temporal(x1, qus_score)
        x2 = self.ceus_temporal(x2, qceus_score)
        fusion = torch.cat([x1, x2], dim=1)
        out = self.fc(fusion)
        return out
    
class all_net(nn.Module):
    def __init__(self, num_classes=1):
        super().__init__()
        self.spatia_feature = resnet34()
        self.us_temporal = CTtopkbimamba(**Ttopkbimamba_config)
        self.ceus_temporal = CTtopkbimamba(**Ttopkbimamba_config)
        self.ceus_att_us = CrossAttentionScore()
        self.us_att_ceus = CrossAttentionScore()
        self.fc = nn.Linear(1024,num_classes)
    def forward(self, x1, x2):
        x1, x2 = self.spatia_feature(x1,x2)
        qus_score = self.us_att_ceus(x1, x2)
        qceus_score = self.ceus_att_us(x2, x1)
        x1,us_cattenscore,us_attn_weights,us_over_score,us_topk_indices = self.ceus_temporal(x1, qus_score)
        x2,ceus_cattenscore,ceus_attn_weights,ceus_over_score,ceus_topk_indices = self.ceus_temporal(x2, qceus_score)
        fusion = torch.cat([x1, x2], dim=1)
        out = self.fc(fusion)
        return out,us_cattenscore,us_attn_weights,us_over_score,us_topk_indices,ceus_cattenscore,ceus_attn_weights,ceus_over_score,ceus_topk_indices
    
class all_net_v2(nn.Module):
    def __init__(self, num_classes=1):
        super().__init__()
        self.spatia_feature = Dual_resnet34()
        #self.us_temporal = CTtopkbimamba(**Ttopkbimamba_config)
        self.temporal = CTtopkbimamba(**Ttopkbimamba_config)
        self.ceus_att_us = CrossAttentionScore()
        self.us_att_ceus = CrossAttentionScore()
        self.fc = nn.Linear(1024,num_classes)
    def forward(self, x1, x2):
        x1, x2 = self.spatia_feature(x1,x2)
        qus_score = self.us_att_ceus(x1, x2)
        qceus_score = self.ceus_att_us(x2, x1)
        x1 = self.temporal(x1, qus_score)
        x2 = self.temporal(x2, qceus_score)
        fusion = torch.cat([x1, x2], dim=1)
        out = self.fc(fusion)
        return out 


# onlytemporal
class all_temp(nn.Module):
    def __init__(self, num_classes=1):
        super().__init__()
        self.spatia_feature = Dual_resnet34_nospatial()
        #self.us_temporal = CTtopkbimamba(**Ttopkbimamba_config)
        self.temporal = CTtopkbimamba(**Ttopkbimamba_config)
        self.ceus_att_us = CrossAttentionScore()
        self.us_att_ceus = CrossAttentionScore()
        self.fc = nn.Linear(1024,num_classes)
    def forward(self, x1, x2):
        x1,x2 = self.spatia_feature(x1,x2)
        qus_score = self.us_att_ceus(x1, x2)
        qceus_score = self.ceus_att_us(x2, x1)
        x1,_,_,_,_ = self.temporal(x1, qus_score)
        x2,_,_,_,_ = self.temporal(x2, qceus_score)
        fusion = torch.cat([x1, x2], dim=1)
        out = self.fc(fusion)
        return out

# onlySpatial
class all_spatial(nn.Module):
    def __init__(self, num_classes=1):
        super().__init__()
        self.spatia_feature = Dual_resnet34()
        #self.us_temporal = Ttopkbimamba(**Ttopkbimamba_config)
        self.temporal = Ttopkbimamba(**Ttopkbimamba_config)
        self.fc = nn.Linear(1024,num_classes)
    def forward(self, x1, x2):
        x1,x2 = self.spatia_feature(x1,x2)
        x1 = self.temporal(x1)
        x2 = self.temporal(x2)
        fusion = torch.cat([x1, x2], dim=1)
        out = self.fc(fusion)
        return out