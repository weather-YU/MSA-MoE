"""
MoEBiMambaClimateNet.py
─────────────────────────────────────────────────────────────────────────────
完整模型：iTransformer 风格的倒置嵌入 + MoE-BiMamba 编码器

整体流：
    x_enc [B, L, N]
        │
    DataEmbedding_inverted  →  enc_out [B, N, D]  (变量作为 token)
        │
    MoEBiMambaEncoder (e_layers 层)
        │  每层: ConvPre → MoE→ExpertBiMamba → MoEMemoryGate
        │
    LayerNorm
        │
    Linear projector  →  [B, N, pred_len]
        │  permute
    dec_out [B, pred_len, N]

训练时 forward 返回 (pred, lb_loss)，
可在训练脚本中计算：
    loss = criterion(pred, target) + configs.lb_weight * lb_loss
"""

import torch
import torch.nn as nn
from layers.Embed import DataEmbedding_inverted
from layers.MoE_BiMamba_EncDec import MoEBiMambaBlock, MoEBiMambaEncoder


class Model(nn.Module):
    """
    MoE-BiMamba 气候/时序预测模型。

    Configs 需包含：
        seq_len       输入序列长度
        pred_len      预测长度
        enc_in        输入变量数 (N)
        d_model       模型维度
        d_state       Mamba SSM 隐状态维度（记忆容量）
        d_ff          FFN 中间维度（ConvPreprocess point-wise 扩张）
        e_layers      编码器层数
        num_experts   MoE 专家数量
        top_k         每 token 激活专家数
        d_conv        Conv 预处理核大小（默认 4）
        dropout       Dropout 比率
        embed         时间特征嵌入类型
        freq          时间频率
        use_norm      是否使用 RevIN 归一化
        lb_weight     负载均衡损失权重（默认 0.01）
        output_attention  是否返回注意力（兼容接口，本模型无注意力）
    """

    def __init__(self, configs):
        super().__init__()
        self.seq_len          = configs.seq_len
        self.pred_len         = configs.pred_len
        self.use_norm         = configs.use_norm
        self.lb_weight        = getattr(configs, 'lb_weight', 0.01)
        self.output_attention = getattr(configs, 'output_attention', False)

        # ── 倒置嵌入：把变量 N 当成序列 token ─────────────────────────────
        self.enc_embedding = DataEmbedding_inverted(
            configs.seq_len,
            configs.d_model,
            configs.embed,
            configs.freq,
            configs.dropout,
        )

        # ── MoE-BiMamba 编码器 ─────────────────────────────────────────────
        self.encoder = MoEBiMambaEncoder(
            layers=[
                MoEBiMambaBlock(
                    d_model     = configs.d_model,
                    num_experts = configs.num_experts,
                    top_k       = configs.top_k,
                    d_state     = configs.d_state,
                    d_conv      = getattr(configs, 'd_conv', 4),
                    dropout     = configs.dropout,
                )
                for _ in range(configs.e_layers)
            ],
            norm_layer=nn.LayerNorm(configs.d_model),
        )

        # ── 输出投影：D → pred_len ──────────────────────────────────────────
        self.projector = nn.Linear(configs.d_model, configs.pred_len, bias=True)

    # ─────────────────────────────────────────────────────────────────────────

    def forecast(self, x_enc, x_mark_enc, x_dec=None, x_mark_dec=None):
        """
        x_enc:      [B, L, N]
        x_mark_enc: [B, L, time_features]
        Returns:
            dec_out: [B, pred_len, N]
            lb:      scalar (负载均衡损失，训练时用于正则)
        """
        # ── RevIN 实例归一化 ──────────────────────────────────────────────
        if self.use_norm:
            means  = x_enc.mean(1, keepdim=True).detach()
            x_enc  = x_enc - means
            stdev  = torch.sqrt(
                torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5
            )
            x_enc  = x_enc / stdev

        _, _, N = x_enc.shape   # B L N

        # ── 倒置嵌入：[B, L, N] → [B, N, D] ─────────────────────────────
        enc_out = self.enc_embedding(x_enc, x_mark_enc)   # [B, N, D]

        # ── MoE-BiMamba 编码 ──────────────────────────────────────────────
        enc_out, lb = self.encoder(enc_out)                # [B, N, D]

        # ── 投影：[B, N, D] → [B, N, S] → [B, S, N] ─────────────────────
        dec_out = self.projector(enc_out).permute(0, 2, 1)[:, :, :N]

        # ── 反归一化 ──────────────────────────────────────────────────────
        if self.use_norm:
            dec_out = dec_out * stdev[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1)
            dec_out = dec_out + means[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1)

        return dec_out, lb

    # ─────────────────────────────────────────────────────────────────────────

    def forward(self, x_enc, x_mark_enc, x_dec=None, x_mark_dec=None, mask=None):
        """
        统一接口，返回 (pred, lb_loss)。

        训练脚本中使用：
            pred, lb = model(x_enc, x_mark_enc, x_dec, x_mark_dec)
            loss = criterion(pred, target) + model.lb_weight * lb
        """
        dec_out, lb = self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)
        return dec_out[:, -self.pred_len:, :], lb   # [B, pred_len, N], scalar
