import torch
import torch.nn as nn
import torch.nn.functional as F
from model.MGTUMamba_JMoE import (
    TopKRouter, MGTMamba, MGTUExpert, _EXPERT_SCALE_SETS
)


class HiddenFeatureRouter(TopKRouter):
    """仅基于隐藏特征的门控（无显式非平稳信号）= 论文中的 w/o NSA Router"""
    pass


class VolatilityRouter(TopKRouter):
    """非平稳感知路由（NSA Router）：隐藏特征 + 局部波动率"""
    def __init__(self, d_model, num_experts, top_k, signal_dim=1):
        super().__init__(d_model, num_experts, top_k)
        self.signal_dim = signal_dim
        self.gate = nn.Linear(d_model + signal_dim, num_experts, bias=False)

    def forward(self, x, signal):
        B, L, D = x.shape
        feat = torch.cat([x, signal.expand(-1, L, self.signal_dim)], dim=-1)
        logits = self.gate(feat)
        probs = F.softmax(logits, dim=-1)
        topk_w, topk_i = probs.topk(self.top_k, dim=-1)
        topk_w = topk_w / (topk_w.sum(dim=-1, keepdim=True) + 1e-9)
        one_hot = F.one_hot(topk_i[..., 0], num_classes=self.num_experts).float()
        f_e = one_hot.mean(dim=[0, 1])
        P_e = probs.mean(dim=[0, 1])
        lb = self.num_experts * (f_e * P_e).sum()
        return topk_w, topk_i, lb


class MMDRouter(VolatilityRouter):
    """MMD 分布偏移路由：隐藏特征 + 前后半窗 MMD 偏移量（结构同 VolatilityRouter）"""
    pass


class RouterJMambaMoELayer(nn.Module):
    def __init__(self, d_model, d_state=16, d_ff=None, num_experts=8, top_k=2,
                 mamba_scales=(1, 3, 5, 7), expert_scale_sets=None, dropout=0.0,
                 router_type='hidden'):
        super().__init__()
        d_ff = d_ff or 4 * d_model
        self.norm_a = nn.LayerNorm(d_model)
        self.mgt_mamba = MGTMamba(d_model, d_state, mamba_scales, dropout)
        self.norm_b = nn.LayerNorm(d_model)
        if router_type == 'vol':
            self.router = VolatilityRouter(d_model, num_experts, top_k, signal_dim=1)
        elif router_type == 'mmd':
            self.router = MMDRouter(d_model, num_experts, top_k, signal_dim=1)
        else:
            self.router = HiddenFeatureRouter(d_model, num_experts, top_k)
        if expert_scale_sets is None:
            expert_scale_sets = [_EXPERT_SCALE_SETS[i % len(_EXPERT_SCALE_SETS)]
                                 for i in range(num_experts)]
        self.experts = nn.ModuleList([
            MGTUExpert(d_model, d_ff, expert_scale_sets[i], dropout)
            for i in range(num_experts)
        ])
        self.top_k = top_k
        self.num_e = num_experts
        self.alpha_raw = nn.Parameter(torch.zeros(1))
        self.drop = nn.Dropout(dropout)
        self.use_signal = router_type in ('vol', 'mmd')

    def _dispatch(self, x, signal):
        B, L, D = x.shape
        if self.use_signal:
            weights, indices, lb = self.router(x, signal)
        else:
            weights, indices, lb = self.router(x)
        x_flat = x.reshape(B * L, D)
        out_flat = torch.zeros_like(x_flat)
        for k in range(self.top_k):
            idx = indices[..., k].reshape(B * L)
            w = weights[..., k].reshape(B * L, 1)
            for e, expert in enumerate(self.experts):
                mask = (idx == e)
                if not mask.any():
                    continue
                e_in = x_flat[mask].unsqueeze(0)
                e_out = expert(e_in).squeeze(0)
                out_flat[mask] = out_flat[mask] + w[mask] * e_out
        return out_flat.reshape(B, L, D), lb

    def forward(self, x, signal):
        branch_a = self.mgt_mamba(x)
        x_norm_b = self.norm_b(x)
        moe_out, lb_loss = self._dispatch(x_norm_b, signal)
        branch_b = x + self.drop(moe_out)
        alpha = torch.sigmoid(self.alpha_raw)
        out = alpha * branch_a + (1.0 - alpha) * branch_b
        return out, lb_loss


class RouterJMambaMoEForecast(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.use_norm = getattr(configs, 'use_norm', True)
        self.aux_loss_weight = getattr(configs, 'aux_loss_weight', 1e-2)
        self.router_type = getattr(configs, 'router_type', 'hidden')
        self.input_proj = nn.Linear(configs.seq_len, configs.d_model)
        mamba_scales = getattr(configs, 'mamba_scales', (1, 3, 5, 7))
        self.layers = nn.ModuleList([
            RouterJMambaMoELayer(
                d_model=configs.d_model, d_state=configs.d_state,
                d_ff=getattr(configs, 'd_ff', 4 * configs.d_model),
                num_experts=configs.num_experts, top_k=configs.top_k,
                mamba_scales=mamba_scales, dropout=configs.dropout,
                router_type=self.router_type,
            ) for _ in range(configs.e_layers)
        ])
        self.norm = nn.LayerNorm(configs.d_model)
        self.projector = nn.Linear(configs.d_model, configs.pred_len, bias=True)

    def _norm(self, x):
        means = x.mean(1, keepdim=True).detach()
        x = x - means
        stdev = torch.sqrt(torch.var(x, dim=1, keepdim=True, unbiased=False) + 1e-5)
        return x / stdev, means, stdev

    def _denorm(self, x, means, stdev):
        return (x * stdev[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1)
                + means[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))

    def _compute_signal(self, x_raw):
        B, L, N = x_raw.shape
        if self.router_type == 'vol':
            sig = x_raw.std(dim=1, unbiased=False)   # [B, N] 逐变量时间维波动率
            return sig.unsqueeze(-1)                 # [B, N, 1]
        if self.router_type == 'mmd':
            half = L // 2
            a = x_raw[:, :half, :]
            b = x_raw[:, half:, :]
            sigma = x_raw.std(dim=1, unbiased=False).clamp(min=1e-3)  # [B, N]
            sig = torch.zeros(B, N, device=x_raw.device)
            for n in range(N):
                an = a[:, :, n]   # [B, half]
                bn = b[:, :, n]
                s2 = (sigma[:, n] ** 2).unsqueeze(-1).unsqueeze(-1)   # [B,1,1]
                xx = torch.exp(-((an[:, :, None] - an[:, None, :]) ** 2) / (2 * s2))
                yy = torch.exp(-((bn[:, :, None] - bn[:, None, :]) ** 2) / (2 * s2))
                xy = torch.exp(-((an[:, :, None] - bn[:, None, :]) ** 2) / (2 * s2))
                sig[:, n] = xx.mean(dim=(1, 2)) + yy.mean(dim=(1, 2)) - 2 * xy.mean(dim=(1, 2))
            return sig.unsqueeze(-1)                 # [B, N, 1]
        return None

    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None, mask=None):
        B, L, N = x_enc.shape
        signal = self._compute_signal(x_enc)
        if self.use_norm:
            x_enc, means, stdev = self._norm(x_enc)
        enc = self.input_proj(x_enc.permute(0, 2, 1))
        lb_total = torch.zeros(1, device=x_enc.device)
        for layer in self.layers:
            enc, lb = layer(enc, signal)
            lb_total = lb_total + lb
        lb_total = lb_total / len(self.layers)
        enc = self.norm(enc)
        dec_out = self.projector(enc).permute(0, 2, 1)[:, :, :N]
        if self.use_norm:
            dec_out = self._denorm(dec_out, means, stdev)
        return dec_out, lb_total * self.aux_loss_weight


Model = RouterJMambaMoEForecast
