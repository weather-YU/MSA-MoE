"""
moe_layer.py  (保留原始 MoELayer，供 MambaMoEForecast 向后兼容使用)
─────────────────────────────────────────────────────────────────────────────
新架构的核心 MoE 逻辑已迁移至：
    layers/MoE_BiMamba_EncDec.py  →  MoEMemoryGate（深度集成版）

本文件保留 MoELayer 供旧模型使用，同时增加了：
  - 训练时 jitter noise
  - top-k 归一化
  - 正确的双重负载均衡损失（fraction + mean prob 均考虑）
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class Expert(nn.Module):
    """两层 FFN 专家，GELU 激活"""
    def __init__(self, d_model: int, d_ff: int = None):
        super().__init__()
        d_ff = d_ff or d_model * 4
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MoELayer(nn.Module):
    """
    标准 MoE 层（FFN 替换版本）。

    Args:
        d_model:     输入/输出特征维度
        num_experts: 专家总数
        top_k:       每 token 激活专家数
        d_ff:        专家内部 FFN 维度（默认 4 * d_model）
    """
    def __init__(
        self,
        d_model:     int,
        num_experts: int = 4,
        top_k:       int = 1,
        d_ff:        int = None,
    ):
        super().__init__()
        self.num_experts = num_experts
        self.top_k       = top_k
        self.gate        = nn.Linear(d_model, num_experts, bias=False)
        self.experts     = nn.ModuleList([Expert(d_model, d_ff) for _ in range(num_experts)])

    def forward(self, x: torch.Tensor):
        """
        x: [B, L, D]
        return: (out [B, L, D], lb scalar)
        """
        B, L, D  = x.shape
        xf       = x.reshape(-1, D)                    # [B*L, D]

        logits   = self.gate(xf)
        if self.training:
            logits = logits + torch.randn_like(logits) * 0.1
        probs    = F.softmax(logits, dim=-1)           # [B*L, E]

        topk_w, topk_i = probs.topk(self.top_k, dim=-1)
        topk_w   = topk_w / (topk_w.sum(-1, keepdim=True) + 1e-9)

        out = torch.zeros_like(xf)
        for k in range(self.top_k):
            for e in range(self.num_experts):
                mask = (topk_i[:, k] == e)
                if mask.any():
                    out[mask] += topk_w[mask, k : k + 1] * self.experts[e](xf[mask])

        # 负载均衡损失
        f  = torch.stack([(topk_i[:, 0] == e).float().mean() for e in range(self.num_experts)])
        lb = self.num_experts * (f * probs.mean(0)).sum()

        return out.reshape(B, L, D), lb
