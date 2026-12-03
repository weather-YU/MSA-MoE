"""
MoE_BiMamba_EncDec.py
─────────────────────────────────────────────────────────────────────────────
深度集成架构，四个阶段紧密耦合：

  ┌─────────────────────────────────────────────────────┐
  │  Input x  [B, L, D]                                 │
  │     │                                               │
  │  ① ConvPreprocess (Mamba风格深度可分离卷积)           │
  │     │  提取局部时序模式，生成上下文感知特征              │
  │     │                                               │
  │  ② MoE Router → top-k 专家选择                       │
  │     │  对每个 token 独立路由，选择最适合的专家          │
  │     │                                               │
  │  ③ ExpertBiMamba (每个专家独立的双向Mamba)             │
  │     │  fwd_Mamba(x) + bwd_Mamba(flip(x)).flip       │
  │     │  门控融合 fwd/bwd，捕获双向长程依赖              │
  │     │                                               │
  │  ④ MoEMemoryGate (MoE专家控制的遗忘/记忆决策)         │
  │     │  用历史状态 + 当前特征联合路由                   │
  │     │  每个 memory expert 输出门控向量 g ∈ [0,1]^D   │
  │     │  out = g * x_current + (1-g) * x_history      │
  │     │  (g≈1 → 记住当前，g≈0 → 保留历史)              │
  └─────────────────────────────────────────────────────┘
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from mamba_ssm import Mamba


# ─────────────────────────────────────────────────────────────────────────────
# ① Conv Preprocessing  (Mamba 内部 conv 的外化版本)
# ─────────────────────────────────────────────────────────────────────────────

class ConvPreprocess(nn.Module):
    """
    Mamba 风格的深度可分离卷积预处理。

    原始 Mamba 在 SSM 前做 depthwise conv 提取局部模式，
    这里将其显式抽出并加强为 depth-wise + point-wise 两步，
    生成更丰富的局部上下文特征再送入 MoE。

    Args:
        d_model: 特征维度
        d_conv:  卷积核大小（因果 padding = d_conv-1）
    """
    def __init__(self, d_model: int, d_conv: int = 4):
        super().__init__()
        # depth-wise: 每个通道独立卷积，捕获局部时序模式
        self.dw_conv = nn.Conv1d(
            d_model, d_model,
            kernel_size=d_conv,
            padding=d_conv - 1,
            groups=d_model          # 完全 depth-wise
        )
        # point-wise: 跨通道交互，提升特征表达
        self.pw_conv = nn.Conv1d(d_model, d_model, kernel_size=1)
        self.norm = nn.LayerNorm(d_model)
        self.act  = nn.SiLU()       # Mamba 用的激活

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, L, D]
        return: [B, L, D]
        """
        h = x.transpose(1, 2)                    # [B, D, L]
        h = self.dw_conv(h)[..., :x.shape[1]]    # 因果裁剪保持长度 L
        h = self.act(self.pw_conv(h))
        h = h.transpose(1, 2)                    # [B, L, D]
        return self.norm(h)


# ─────────────────────────────────────────────────────────────────────────────
# ③ Expert Bidirectional Mamba  (每个专家独立的双向 Mamba 融合单元)
# ─────────────────────────────────────────────────────────────────────────────

class ExpertBiMamba(nn.Module):
    """
    单个专家的双向 Mamba 融合模块。

    架构：
        fwd  = Mamba(x)                  前向：捕获过去→现在的依赖
        bwd  = Mamba(flip(x)).flip()     反向：捕获未来→现在的依赖

        gate = sigmoid(W * [fwd, bwd])   学习自适应融合权重
        out  = gate ⊙ proj([fwd, bwd])  门控投影输出

    每个专家独立拥有自己的 fwd/bwd Mamba 参数，
    专家之间可以学习不同频率/尺度的时序模式。

    Args:
        d_model: 特征维度
        d_state: SSM 隐状态维度（控制记忆容量）
    """
    def __init__(self, d_model: int, d_state: int = 16):
        super().__init__()
        self.mamba_fwd = Mamba(d_model=d_model, d_state=d_state, d_conv=2, expand=1)
        self.mamba_bwd = Mamba(d_model=d_model, d_state=d_state, d_conv=2, expand=1)
        # 门控融合：决定前向/反向各贡献多少
        self.gate_proj = nn.Linear(d_model * 2, d_model)
        self.out_proj  = nn.Linear(d_model * 2, d_model)
        self.norm      = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, L, D]
        return: [B, L, D]
        """
        fwd_out = self.mamba_fwd(x)                          # [B, L, D]
        bwd_out = self.mamba_bwd(x.flip(1)).flip(1)          # [B, L, D]
        combined = torch.cat([fwd_out, bwd_out], dim=-1)     # [B, L, 2D]
        gate = torch.sigmoid(self.gate_proj(combined))       # [B, L, D]
        out  = gate * self.out_proj(combined)                # [B, L, D]
        return self.norm(out)


# ─────────────────────────────────────────────────────────────────────────────
# ④ MoE Memory Gate  (替代 Mamba 标准门控 → MoE 专家控制遗忘/记忆)
# ─────────────────────────────────────────────────────────────────────────────

class MoEMemoryGate(nn.Module):
    """
    MoE 专家控制的记忆门控模块，替换 Mamba Encoder 中的标准门控机制。

    原始 Mamba 的记忆决策由 Δ(delta) 参数控制：
        Δ 大 → 快速更新状态（遗忘旧信息）
        Δ 小 → 缓慢更新状态（保留历史）

    本模块用 MoE 在更高层面模拟这一机制：
        router(x_current, x_history) → 选 top-k memory expert
        每个 expert 输出门向量 g ∈ [0,1]^D
        out = g ⊙ x_current + (1-g) ⊙ x_history

    不同专家自然分化为不同记忆策略：
        "遗忘专家"：g ≈ 1，优先当前输入
        "记忆专家"：g ≈ 0，优先保留历史状态
        "选择专家"：g ≈ 0.5，平衡当前与历史

    Args:
        d_model:     特征维度
        num_experts: 记忆专家数量
        top_k:       每个 token 激活的专家数
    """
    def __init__(self, d_model: int, num_experts: int = 4, top_k: int = 2):
        super().__init__()
        self.num_experts = num_experts
        self.top_k       = top_k

        # 路由器：联合当前特征与历史状态决定使用哪个记忆策略
        self.router = nn.Linear(d_model * 2, num_experts, bias=False)

        # 每个记忆专家：输入=当前+历史拼接，输出=门控向量
        self.memory_experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d_model * 2, d_model),
                nn.SiLU(),
                nn.Linear(d_model, d_model),
                nn.Sigmoid()   # 门控值域 [0,1]
            )
            for _ in range(num_experts)
        ])

        self.norm = nn.LayerNorm(d_model)

    def forward(
        self,
        x_current: torch.Tensor,   # [B, L, D] — 当前层处理后的特征
        x_history: torch.Tensor,   # [B, L, D] — 残差/历史累积状态
    ):
        """
        Returns:
            out: [B, L, D]  经门控融合后的输出
            lb:  scalar     负载均衡损失
        """
        B, L, D = x_current.shape
        ctx      = torch.cat([x_current, x_history], dim=-1)  # [B, L, 2D]
        ctx_flat = ctx.reshape(-1, 2 * D)                      # [B*L, 2D]

        # ── 路由 ──────────────────────────────────────────────────────────
        logits = self.router(ctx_flat)                         # [B*L, E]
        if self.training:
            logits = logits + torch.randn_like(logits) * 0.1  # 训练时添加噪声防止路由坍塌
        probs       = F.softmax(logits, dim=-1)
        topk_w, topk_i = probs.topk(self.top_k, dim=-1)
        topk_w      = topk_w / (topk_w.sum(-1, keepdim=True) + 1e-9)

        # ── 聚合专家门控输出 ───────────────────────────────────────────────
        gate_out = torch.zeros(B * L, D, device=x_current.device)
        for k in range(self.top_k):
            for e in range(self.num_experts):
                mask = (topk_i[:, k] == e)
                if mask.any():
                    g = self.memory_experts[e](ctx_flat[mask])     # [M, D]
                    gate_out[mask] += topk_w[mask, k : k + 1] * g

        gate_out = gate_out.reshape(B, L, D)

        # ── 记忆融合：g≈1 记住当前，g≈0 保留历史 ─────────────────────────
        out = gate_out * x_current + (1.0 - gate_out) * x_history

        # ── 负载均衡损失 ──────────────────────────────────────────────────
        f  = torch.stack([(topk_i[:, 0] == e).float().mean() for e in range(self.num_experts)])
        lb = self.num_experts * (f * probs.mean(0)).sum()

        return self.norm(out), lb


# ─────────────────────────────────────────────────────────────────────────────
# 完整 Block：① Conv → ② MoE Routing → ③ Expert BiMamba → ④ MoE Memory Gate
# ─────────────────────────────────────────────────────────────────────────────

class MoEBiMambaBlock(nn.Module):
    """
    四阶段紧密集成的 MoE-BiMamba 模块。

    数据流：
        x ──► LayerNorm ──► ConvPreprocess          (① 局部特征提取)
               │
               ├──► [Expert₀(BiMamba), ..., ExpertN(BiMamba)]  (③ 全部专家并行)
               │         ↑
               └──► MoE Router (top-k 权重)         (② 专家选择)
                         │
                    加权求和 → moe_out
                         │
                    MoEMemoryGate(moe_out, x)        (④ 记忆决策)
                         │
                    residual + out_proj(gated)

    Args:
        d_model:     模型维度
        num_experts: 专家数量（路由专家 & 记忆专家共用）
        top_k:       每 token 激活的专家数
        d_state:     Mamba SSM 隐状态维度
        d_conv:      Conv 预处理卷积核大小
        dropout:     Dropout 比率
    """
    def __init__(
        self,
        d_model:     int = 256,
        num_experts: int = 4,
        top_k:       int = 2,
        d_state:     int = 16,
        d_conv:      int = 4,
        dropout:     float = 0.1,
    ):
        super().__init__()
        self.num_experts = num_experts
        self.top_k       = top_k

        self.norm_pre = nn.LayerNorm(d_model)

        # ① Conv 预处理
        self.conv_pre = ConvPreprocess(d_model, d_conv)

        # ② MoE 路由器
        self.router = nn.Linear(d_model, num_experts, bias=False)

        # ③ 每个专家独立的双向 Mamba
        self.experts = nn.ModuleList([
            ExpertBiMamba(d_model, d_state)
            for _ in range(num_experts)
        ])

        # ④ MoE 记忆门控（替换 Mamba 标准门控）
        self.memory_gate = MoEMemoryGate(d_model, num_experts, top_k)

        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout  = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor):
        """
        x: [B, L, D]
        return: (out [B, L, D], lb scalar)
        """
        residual = x

        # ── ① Conv 局部特征提取 ───────────────────────────────────────────
        x_pre = self.conv_pre(self.norm_pre(x))        # [B, L, D]

        # ── ② MoE 路由 ───────────────────────────────────────────────────
        B, L, D = x_pre.shape
        x_flat  = x_pre.reshape(-1, D)                 # [B*L, D]

        logits = self.router(x_flat)                   # [B*L, E]
        if self.training:
            logits = logits + torch.randn_like(logits) * 0.1
        probs        = F.softmax(logits, dim=-1)
        topk_w, topk_i = probs.topk(self.top_k, dim=-1)
        topk_w       = topk_w / (topk_w.sum(-1, keepdim=True) + 1e-9)

        topk_w_seq = topk_w.reshape(B, L, self.top_k)     # [B, L, K]
        topk_i_seq = topk_i.reshape(B, L, self.top_k)     # [B, L, K]

        # ── ③ 所有专家并行处理完整序列（BiMamba 需要完整上下文）────────────
        expert_outs = torch.stack(
            [expert(x_pre) for expert in self.experts], dim=2
        )                                              # [B, L, E, D]

        # 按路由权重聚合 top-k 专家输出
        b_idx = torch.arange(B, device=x.device).unsqueeze(1).expand(B, L)
        l_idx = torch.arange(L, device=x.device).unsqueeze(0).expand(B, L)

        moe_out = torch.zeros(B, L, D, device=x.device)
        for k in range(self.top_k):
            e_idx   = topk_i_seq[:, :, k]             # [B, L]
            w       = topk_w_seq[:, :, k].unsqueeze(-1)  # [B, L, 1]
            chosen  = expert_outs[b_idx, l_idx, e_idx]   # [B, L, D]
            moe_out = moe_out + w * chosen

        # 路由负载均衡损失
        f_route  = torch.stack([(topk_i[:, 0] == e).float().mean() for e in range(self.num_experts)])
        lb_route = self.num_experts * (f_route * probs.mean(0)).sum()

        # ── ④ MoE 记忆门控（遗忘/记忆决策）─────────────────────────────
        gated_out, lb_mem = self.memory_gate(moe_out, residual)

        out = residual + self.dropout(self.out_proj(gated_out))
        lb  = (lb_route + lb_mem) * 0.5

        return out, lb


# ─────────────────────────────────────────────────────────────────────────────
# Encoder
# ─────────────────────────────────────────────────────────────────────────────

class MoEBiMambaEncoder(nn.Module):
    """
    堆叠多个 MoEBiMambaBlock 的编码器。
    自动汇总每层的负载均衡损失并取均值。
    """
    def __init__(self, layers: list, norm_layer: nn.Module = None):
        super().__init__()
        self.layers = nn.ModuleList(layers)
        self.norm   = norm_layer

    def forward(self, x: torch.Tensor):
        """
        x: [B, L, D]
        return: (out [B, L, D], avg_lb scalar)
        """
        lb_total = 0.0
        for layer in self.layers:
            x, lb    = layer(x)
            lb_total = lb_total + lb
        if self.norm is not None:
            x = self.norm(x)
        return x, lb_total / len(self.layers)
