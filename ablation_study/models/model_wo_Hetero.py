import torch
from model.MGTUMamba_JMoE import *

# 消融修改：将所有专家的尺度统一为 (3,)，移除异构性
_EXPERT_SCALE_SETS_UNIFORM = [(3,)] * 16 

class JMambaMoELayer_wo_Hetero(JMambaMoELayer):
    def __init__(self, *args, **kwargs):
        # 强制传入统一的尺度集
        kwargs['expert_scale_sets'] = _EXPERT_SCALE_SETS_UNIFORM[:kwargs['num_experts']]
        super().__init__(*args, **kwargs)

class JMambaMoEForecast_wo_Hetero(JMambaMoEForecast):
    def __init__(self, configs):
        super().__init__(configs)
        self.layers = nn.ModuleList([
            JMambaMoELayer_wo_Hetero(
                d_model=configs.d_model, d_state=configs.d_state,
                num_experts=configs.num_experts, top_k=configs.top_k,
                dropout=configs.dropout
            ) for _ in range(configs.e_layers)
        ])

Model = JMambaMoEForecast_wo_Hetero
