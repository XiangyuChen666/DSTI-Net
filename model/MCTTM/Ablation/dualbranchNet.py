import torch
from torch import nn
from model.MCTTM.Config.MST_Config import Ttopkbimamba_config
from model.MCTTM.resnet import resnet34
from model.temporal_module.TopkBimamba import Ttopkbimamba


class feature_extract(nn.Module):
    def __init__(self, final_pool='mean'):
        super().__init__()
        self.Feature_Extractor = resnet34()
        self.pool = final_pool
        self.temporal_model = Ttopkbimamba(**Ttopkbimamba_config)
        self.final_pool = final_pool

    def forward(self, x):
        x = self.Feature_Extractor(x)
        x = self.temporal_model(x)
        return x

class dualbranchNet_cat(nn.Module):
    def __init__(self, num_classes=1):
        super().__init__()
        self.us_branch = feature_extract(final_pool='mean')
        self.ceus_branch = feature_extract(final_pool='mean')
        self.fc = nn.Linear(1024,num_classes)

    def forward(self, x1, x2):
        x1 = self.us_branch(x1)
        x2 = self.ceus_branch(x2)
        fusion = torch.cat([x1, x2], dim=1)
        out = self.fc(fusion)
        return out