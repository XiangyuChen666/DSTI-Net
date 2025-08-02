# config.py
from model.temporal_module.TopkBimamba import Ttopkbimamba

mst_config = {
    'seq_length':64,
    'feature_dim':512,
    'embedding_dim':512,
    'T_depth':8,
    'M_depth':8,
    'heads':4,
    'dim_head':128,
    'mlp_dim':1024,
    'pool_type':'all',
    'fusion':'concat',
    'dropout':0.,
    'if_pe':False,
}

TE_config = {
    'seq_length':64,
    'feature_dim':512,
    'embedding_dim':512,
    'T_depth':8,
    'heads':4,
    'dim_head':128,
    'mlp_dim':1024,
    'dropout':0.1
}

Ttopkbimamba_config = {
    'seq_length':64,
    'feature_dim':512,
    'embedding_dim':512,
    'T_depth':8,
    'M_depth':8,
    'heads':4,
    'dim_head':128,
    'mlp_dim':1024,
    'pool_type':'all',
    'fusion':'concat',
    'dropout':0.1,
    'k':2
}


