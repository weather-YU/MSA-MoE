import torch
import torch.nn as nn
from model.MGTUMamba_JMoE import *

class JMambaMoELayer_wo_Dual(JMambaMoELayer):
    def forward(self, x: torch.Tensor):
        # 消融修改：只走 Branch A (Mamba)，不走 MoE
        branch_a = self.mgt_mamba(x)
        # 返回 branch_a，lb_loss 设为 0
        return branch_a, torch.zeros(1, device=x.device)

class JMambaMoEForecast_wo_Dual(JMambaMoEForecast):
    def __init__(self, configs):
        super().__init__(configs)
        self.layers = nn.ModuleList([
            JMambaMoELayer_wo_Dual(
                d_model=configs.d_model, d_state=configs.d_state,
                num_experts=configs.num_experts, top_k=configs.top_k,
                dropout=configs.dropout
            ) for _ in range(configs.e_layers)
        ])

Model = JMambaMoEForecast_wo_Dual
