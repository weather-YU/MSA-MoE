import torch
import torch.nn as nn
from model.MGTUMamba_JMoE import *

# 消融变体：w/o Fusion Hub（移除态势感知融合中枢）
# 将可学习的自适应融合权重 alpha 替换为固定等权融合 alpha=0.5

class JMambaMoELayer_wo_Fusion(JMambaMoELayer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.alpha_raw.requires_grad_(False)

    def forward(self, x: torch.Tensor):
        branch_a = self.mgt_mamba(x)
        x_norm_b = self.norm_b(x)
        moe_out, lb_loss = self._dispatch(x_norm_b)
        branch_b = x + self.drop(moe_out)
        alpha = 0.5
        out = alpha * branch_a + (1.0 - alpha) * branch_b
        return out, lb_loss


class JMambaMoEForecast_wo_Fusion(JMambaMoEForecast):
    def __init__(self, configs):
        super().__init__(configs)
        self.layers = nn.ModuleList([
            JMambaMoELayer_wo_Fusion(
                d_model=configs.d_model, d_state=configs.d_state,
                d_ff=getattr(configs, 'd_ff', 4 * configs.d_model),
                num_experts=configs.num_experts, top_k=configs.top_k,
                dropout=configs.dropout
            ) for _ in range(configs.e_layers)
        ])

Model = JMambaMoEForecast_wo_Fusion
