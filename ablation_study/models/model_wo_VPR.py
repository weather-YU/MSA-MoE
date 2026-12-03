"""
消融实验变体: w/o VPR (Variable Physical Representation)
═══════════════════════════════════════════════════════════════════════════════

核心思想：
  将"变量物理表征（Inverted Embedding）"替换为"传统的时间步嵌入（Time-step Embedding）"。
  
  原始模型（with VPR）:
    x [B, seq_len, N] → transpose → [B, N, seq_len] → Linear(seq_len, d_model) → [B, N, d_model]
    Token = 变量（variate），序列维度 = N

  消融模型（w/o VPR）:
    x [B, seq_len, N] → Linear(N, d_model) → [B, seq_len, d_model]
    Token = 时间步（time step），序列维度 = seq_len

关键优化点：
  1. 输出投影简化：直接用 Linear(d_model, pred_len * N) 替代两步映射
  2. 修复 _denorm 维度处理
  3. 代码结构更清晰，便于对比分析
═══════════════════════════════════════════════════════════════════════════════
"""

import torch
import torch.nn as nn
from model.MGTUMamba_JMoE import JMambaMoELayer


class Model(nn.Module):
    """
    消融实验变体: w/o VPR
    
    将"变量物理表征（Inverted Embedding）"替换为"传统的时间步嵌入（Time-step Embedding）"。
    此时 Token 是时间点，而不是变量。
    """
    
    def __init__(self, configs):
        super(Model, self).__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.enc_in = configs.enc_in  # 变量数 N
        self.use_norm = getattr(configs, 'use_norm', True)
        self.aux_loss_weight = getattr(configs, 'aux_loss_weight', 1e-2)

        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # 【核心修改点 1】传统时间步嵌入
        # 输入维度是变量数 N，将每个时间步的 N 维特征映射到 d_model
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        self.input_proj = nn.Linear(self.enc_in, configs.d_model)

        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # 核心层：与原始模型保持一致
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        self.layers = nn.ModuleList([
            JMambaMoELayer(
                d_model=configs.d_model,
                d_state=configs.d_state,
                d_ff=getattr(configs, 'd_ff', 4 * configs.d_model),
                num_experts=configs.num_experts,
                top_k=configs.top_k,
                mamba_scales=getattr(configs, 'mamba_scales', (1, 3, 5, 7)),
                dropout=configs.dropout,
            )
            for _ in range(configs.e_layers)
        ])

        self.norm = nn.LayerNorm(configs.d_model)
        
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # 【核心修改点 2】输出投影简化
        # 直接从 d_model 映射到 pred_len * N，然后 reshape
        # 避免了原代码中 projector + predict_layer 的两步映射和多次 permute
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        self.projector = nn.Linear(configs.d_model, self.pred_len * self.enc_in)

    def _norm(self, x):
        """可逆实例归一化（在时间轴上计算均值/标准差）"""
        means = x.mean(1, keepdim=True).detach()  # [B, 1, N]
        x = x - means
        stdev = torch.sqrt(
            torch.var(x, dim=1, keepdim=True, unbiased=False) + 1e-5
        )  # [B, 1, N]
        x = x / stdev
        return x, means, stdev

    def _denorm(self, x, means, stdev):
        """
        反归一化
        
        Args:
            x: [B, pred_len, N]
            means: [B, 1, N]
            stdev: [B, 1, N]
        """
        # 直接广播，无需 squeeze + unsqueeze + repeat
        x = x * stdev + means
        return x

    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None, mask=None):
        """
        Args:
            x_enc: [B, seq_len, N] - 输入序列 (batch, 时间步长, 变量数)
            
        Returns:
            dec_out: [B, pred_len, N] - 预测输出
            lb_total: 标量 - 负载均衡损失
        """
        B, L, N = x_enc.shape
        assert L == self.seq_len, f"输入序列长度 {L} 与配置 {self.seq_len} 不匹配"
        assert N == self.enc_in, f"变量数 {N} 与配置 {self.enc_in} 不匹配"

        # ── Step 1: 可逆实例归一化 ──────────────────────────────────────
        if self.use_norm:
            x_enc, means, stdev = self._norm(x_enc)

        # ── Step 2: 传统时间步嵌入（w/o VPR 核心逻辑）──────────────────
        # x_enc: [B, L, N] → enc: [B, L, d_model]
        # 每个时间步的 N 维特征被映射为 d_model 维的 token
        enc = self.input_proj(x_enc)

        # ── Step 3: 通过 JMambaMoE 层 ──────────────────────────────────
        lb_total = torch.zeros(1, device=x_enc.device)
        for layer in self.layers:
            enc, lb = layer(enc)
            lb_total = lb_total + lb
        lb_total = lb_total / len(self.layers)

        # ── Step 4: 归一化 + 输出投影 ──────────────────────────────────
        enc = self.norm(enc)  # [B, L, d_model]

        # 直接从最后一个时间步（或全局池化）预测未来
        # 方案 A: 使用最后一个时间步的特征（更符合因果性）
        # enc_last = enc[:, -1, :]  # [B, d_model]
        
        # 方案 B: 使用全局平均池化（更稳定）
        enc_pooled = enc.mean(dim=1)  # [B, d_model]

        # 投影到预测空间: [B, d_model] → [B, pred_len * N] → [B, pred_len, N]
        dec_out = self.projector(enc_pooled)  # [B, pred_len * N]
        dec_out = dec_out.reshape(B, self.pred_len, N)  # [B, pred_len, N]

        # ── Step 5: 反归一化 ────────────────────────────────────────────
        if self.use_norm:
            dec_out = self._denorm(dec_out, means, stdev)

        return dec_out, lb_total * self.aux_loss_weight


# ══════════════════════════════════════════════════════════════════════════════
# 快速测试
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    from types import SimpleNamespace

    cfg = SimpleNamespace(
        seq_len=96,
        pred_len=48,
        enc_in=7,
        d_model=64,
        d_state=16,
        d_ff=256,
        e_layers=3,
        num_experts=8,
        top_k=2,
        mamba_scales=(1, 3, 5, 7),
        dropout=0.1,
        use_norm=True,
        aux_loss_weight=1e-2,
    )

    model = Model(cfg)
    total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters : {total:,}")

    x = torch.randn(4, cfg.seq_len, cfg.enc_in)
    out, lb = model(x)
    print(f"Input  shape : {x.shape}")
    print(f"Output shape : {out.shape}")
    print(f"LB loss      : {lb.item():.6f}")

    assert out.shape == (4, cfg.pred_len, cfg.enc_in), "Output shape mismatch!"
    print("All checks passed ✓")