import torch
import torch.nn as nn
from mamba_ssm import Mamba

from layers.Embed import DataEmbedding_inverted
from layers.moe_layer import MoELayer


class MambaMoEBlock(nn.Module):
    def __init__(self, d_model, num_experts=4, top_k=1, d_state=16, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.mamba = Mamba(
            d_model=d_model,
            d_state=d_state,
            d_conv=4,
            expand=2
        )
        self.moe = MoELayer(d_model, num_experts=num_experts, top_k=top_k)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = x + self.dropout(self.mamba(self.norm1(x)))
        moe_out, lb_loss = self.moe(self.norm2(x))
        x = x + self.dropout(moe_out)
        return x, lb_loss


class Model(nn.Module):
    def __init__(self, configs):
        super(Model, self).__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.output_attention = getattr(configs, 'output_attention', False)
        self.use_norm = getattr(configs, 'use_norm', True)

        self.enc_embedding = DataEmbedding_inverted(
            configs.seq_len,
            configs.d_model,
            configs.embed,
            configs.freq,
            configs.dropout
        )

        self.layers = nn.ModuleList([
            MambaMoEBlock(
                d_model=configs.d_model,
                num_experts=getattr(configs, 'num_experts', 4),
                top_k=getattr(configs, 'top_k', 2),
                d_state=getattr(configs, 'd_state', 8),
                dropout=configs.dropout
            )
            for _ in range(configs.e_layers)
        ])

        self.norm = nn.LayerNorm(configs.d_model)
        self.projector = nn.Linear(configs.d_model, configs.pred_len, bias=True)

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        if self.use_norm:
            means = x_enc.mean(1, keepdim=True).detach()
            x_enc = x_enc - means
            stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
            x_enc = x_enc / stdev

        _, _, N = x_enc.shape  # B L N

        # B L N -> B N E
        enc_out = self.enc_embedding(x_enc, x_mark_enc)

        lb_total = 0.0
        for layer in self.layers:
            enc_out, lb = layer(enc_out)
            lb_total = lb_total + lb

        enc_out = self.norm(enc_out)

        # B N E -> B N S -> B S N
        dec_out = self.projector(enc_out).permute(0, 2, 1)[:, :, :N]

        if self.use_norm:
            dec_out = dec_out * (stdev[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))
            dec_out = dec_out + (means[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))

        lb_total = lb_total / len(self.layers)
        return dec_out, lb_total

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        dec_out, lb_loss = self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)
        return dec_out[:, -self.pred_len:, :], lb_loss
