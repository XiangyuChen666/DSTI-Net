from torch import nn
from model.temporal_module.mamba_temporal import bimamba_temporal
from model.MCTTM.resnet import resnet34
from model.temporal_module.transformer_mamba import Transformer_parallel_Mamba
from model.MCTTM.Config.MST_Config import mst_config
from model.MCTTM.Config.MST_Config import TE_config
from model.Vit import Transformer
from model.temporal_module.TopkBimamba import Ttopkbimamba
from model.MCTTM.Config.MST_Config import Ttopkbimamba_config

class resnet_bimamba(nn.Module):
    def __init__(self, num_classes=1, final_pool='mean'):
        super(resnet_bimamba, self).__init__()
        self.Feature_Extractor = resnet34()
        self.pool = final_pool
        self.temporal_model = bimamba_temporal(dim=512,embed_dim=512, depth=8, if_pe='True', final_pool=self.pool)
        self.fc = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.Feature_Extractor(x)
        x = self.temporal_model(x)
        x = x.mean(dim=1)
        x = self.fc(x)
        return x

class resnet_tmamba(nn.Module):
    def __init__(self, num_classes=1, final_pool='mean'):
        super(resnet_tmamba, self).__init__()
        self.Feature_Extractor = resnet34()
        self.pool = final_pool
        self.temporal_model = Transformer_parallel_Mamba(**mst_config)
        self.final_pool = final_pool
        self.fc = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.Feature_Extractor(x)
        x = self.temporal_model(x)
        x = self.fc(x)
        return x

class resnet_transformer(nn.Module):
    def __init__(self, num_classes=1):
        super(resnet_transformer, self).__init__()
        self.Feature_Extractor = resnet34()
        self.temporal_model = Transformer(**TE_config)
        self.fc = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.Feature_Extractor(x)
        x = self.temporal_model(x)
        x = self.fc(x)
        return x

class resnet_TtopkBimamba(nn.Module):
    def __init__(self, num_classes=1, final_pool='mean'):
        super().__init__()
        self.Feature_Extractor = resnet34()
        self.pool = final_pool
        self.temporal_model = Ttopkbimamba(**Ttopkbimamba_config)
        self.final_pool = final_pool
        self.fc = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.Feature_Extractor(x)
        x = self.temporal_model(x)
        x = self.fc(x)
        return x
