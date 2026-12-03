"""
MGTUMamba_JMoE.py
═════════════════════════════════════════════════════════════════════════════
Architecture overview
─────────────────────────────────────────────────────────────────────────────

  ┌─ 1. MultiScaleGatedTanhUnit (MGTU) ─────────────────────────────────┐
  │   Replaces Mamba's SiLU output gate with a multi-scale Tanh gate.   │
  │   For each scale s:  tanh( DW-Conv_s(x) )                           │
  │   All scales are concatenated, projected through Linear+LayerNorm,   │
  │   then sigmoid-activated to form a ∈ (0,1) gate tensor.             │
  └──────────────────────────────────────────────────────────────────────┘

  ┌─ 2. MGTMamba ────────────────────────────────────────────────────────┐
  │   Mamba SSM block with the SiLU gate replaced by MGTU.              │
  │                                                                      │
  │   h    = LayerNorm(x)                                               │
  │   ssm  = Mamba(h)          ← selective state-space modelling        │
  │   gate = MGTU(h)           ← multi-scale tanh gate  ∈ (0,1)        │
  │   out  = Linear(ssm ⊙ gate)                                         │
  │   return x + Dropout(out)  ← residual                               │
  └──────────────────────────────────────────────────────────────────────┘

  ┌─ 3. JMambaMoELayer ──────────────────────────────────────────────────┐
  │   JMamba-style dual-branch layer:                                    │
  │                                                                      │
  │   ┌── Branch A: shared MGTMamba (global sequential modelling) ──┐   │
  │   │                                                              │   │
  │   x ─┤                                                    ├─ α·A+(1-α)·B → out
  │   │                                                              │   │
  │   └── Branch B: sparse MoE of MGTU experts (local specialists) ─┘   │
  │                                                                      │
  │   • Router: top-k sparse gating with load-balancing aux loss        │
  │   • Each expert has a distinct scale set → heterogeneous RFs        │
  │   • α is a learnable scalar (sigmoid-activated), init 0.5           │
  └──────────────────────────────────────────────────────────────────────┘

  ┌─ 4. JMambaMoEForecast ───────────────────────────────────────────────┐
  │   Full time-series forecasting model (iTransformer-style inverted    │
  │   variate embedding + stack of JMambaMoELayers + linear projector). │
  └──────────────────────────────────────────────────────────────────────┘
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from mamba_ssm import Mamba


# ══════════════════════════════════════════════════════════════════════════════
# 1.  Multi-Scale Gated Tanh Unit  (MGTU)
# ══════════════════════════════════════════════════════════════════════════════

class MultiScaleGatedTanhUnit(nn.Module):
    """
    Multi-scale gated Tanh unit that replaces Mamba's SiLU output gate.

    At each temporal scale s a **depthwise** convolution extracts local
    context and activates it with Tanh.  All scale features are concatenated,
    linearly aggregated, layer-normalised, and passed through Sigmoid to
    produce a [0, 1] gate applied element-wise to the value stream.

    This multi-scale design lets the gate simultaneously consider short-range
    (s=1) and longer-range (s=7) temporal patterns before deciding how much
    of the SSM hidden state to pass through at each position.

    Args:
        d_model  : feature dimension D
        scales   : tuple of convolution kernel sizes (one branch per scale)
        dropout  : dropout probability applied after gating
    """

    def __init__(
        self,
        d_model: int,
        scales: tuple = (1, 3, 5, 7),
        dropout: float = 0.0,
    ):
        super().__init__()
        self.scales = scales

        # One depthwise conv per scale — parameter-efficient, preserves D
        self.convs = nn.ModuleList([
            nn.Conv1d(
                d_model, d_model,
                kernel_size=s,
                padding=s // 2,      # 'same' padding (causal ≈ for odd s)
                groups=d_model,      # depthwise
                bias=False,
            )
            for s in scales
        ])

        # Aggregate multi-scale tanh features → single gate logit
        self.agg  = nn.Linear(d_model * len(scales), d_model, bias=False)
        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x : Tensor [B, L, D]
        Returns:
            gate : Tensor [B, L, D]  with values in (0, 1)
        """
        xc = x.transpose(1, 2)                              # [B, D, L]

        # Multi-scale tanh features
        ms_feats = [
            torch.tanh(conv(xc)).transpose(1, 2)            # [B, L, D]
            for conv in self.convs
        ]

        cat  = torch.cat(ms_feats, dim=-1)                  # [B, L, D*S]
        gate = torch.sigmoid(self.norm(self.agg(cat)))      # [B, L, D]
        return self.drop(gate)


# ══════════════════════════════════════════════════════════════════════════════
# 2.  MGTMamba  –  Mamba block with MGTU replacing the SiLU output gate
# ══════════════════════════════════════════════════════════════════════════════

class MGTMamba(nn.Module):
    """
    Mamba SSM block whose SiLU output gate is replaced by MGTU.

    Standard Mamba computes:
        out = SiLU(z) ⊙ SSM(conv(x_proj))

    MGTMamba replaces  SiLU(z)  with MGTU(h), where h = LayerNorm(x):
        ssm  = Mamba(h)          # Mamba internal gate is still present,
        gate = MGTU(h)           #   but MGTU adds an *outer* multi-scale gate
        out  = Linear(ssm ⊙ gate)

    Using the pre-norm h (not the raw x) for both branches ensures the
    MGTU gate sees the same normalised input as the SSM, which stabilises
    training without requiring any modifications to mamba_ssm internals.

    Args:
        d_model  : feature/model dimension
        d_state  : SSM state expansion (Mamba's d_state parameter)
        scales   : kernel sizes for MGTU branches
        dropout  : dropout after residual projection
    """

    def __init__(
        self,
        d_model: int,
        d_state: int = 16,
        scales: tuple = (1, 3, 5, 7),
        dropout: float = 0.0,
    ):
        super().__init__()
        self.norm     = nn.LayerNorm(d_model)
        # expand=1 keeps internal dimensionality at d_model for efficiency;
        # d_conv=2 is a minimal causal local context inside Mamba.
        self.mamba    = Mamba(d_model=d_model, d_state=d_state,
                              d_conv=2, expand=1)
        self.mgtu     = MultiScaleGatedTanhUnit(d_model, scales, dropout)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.drop     = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x : Tensor [B, L, D]
        Returns:
            Tensor [B, L, D]  (residual connection included)
        """
        h    = self.norm(x)                   # pre-normalise
        ssm  = self.mamba(h)                  # [B, L, D]
        gate = self.mgtu(h)                   # [B, L, D]  ∈ (0, 1)
        out  = self.out_proj(ssm * gate)      # gated & projected
        return x + self.drop(out)             # residual


# ══════════════════════════════════════════════════════════════════════════════
# 3.  Sparse Top-k Router  (Switch Transformer style)
# ══════════════════════════════════════════════════════════════════════════════

class TopKRouter(nn.Module):
    """
    Sparse gating router with auxiliary load-balancing loss.

    For each token the router produces a probability distribution over experts
    via softmax.  The top-k probabilities are selected, renormalised, and used
    to combine expert outputs.  An auxiliary loss (Switch Transformer style)
    encourages uniform expert utilisation:

        L_aux = num_experts · Σ_e  f_e · P_e

    where  f_e  is the fraction of tokens dispatched to expert e (hard count),
    and    P_e  is the mean soft router probability for expert e.

    Args:
        d_model     : input feature dimension
        num_experts : number of experts E
        top_k       : number of experts to activate per token
    """

    def __init__(self, d_model: int, num_experts: int, top_k: int):
        super().__init__()
        self.num_experts = num_experts
        self.top_k       = top_k
        self.gate        = nn.Linear(d_model, num_experts, bias=False)

    def forward(self, x: torch.Tensor):
        """
        Args:
            x : Tensor [B, L, D]
        Returns:
            weights  : Tensor [B, L, k]  – normalised routing weights
            indices  : Tensor [B, L, k]  – selected expert indices
            lb_loss  : scalar Tensor     – auxiliary load-balancing loss
        """
        logits = self.gate(x)                                   # [B, L, E]
        probs  = F.softmax(logits, dim=-1)                      # [B, L, E]

        topk_w, topk_i = probs.topk(self.top_k, dim=-1)        # [B,L,k] each
        # Renormalise selected weights so they sum to 1 per token
        topk_w = topk_w / (topk_w.sum(dim=-1, keepdim=True) + 1e-9)

        # ── Auxiliary load-balancing loss ──────────────────────────────
        # f_e  : fraction of tokens routed to expert e  (hard, from top-1)
        one_hot = F.one_hot(topk_i[..., 0],
                            num_classes=self.num_experts).float()  # [B,L,E]
        f_e = one_hot.mean(dim=[0, 1])          # [E]
        # P_e  : mean soft probability for expert e  (differentiable)
        P_e = probs.mean(dim=[0, 1])            # [E]
        lb_loss = self.num_experts * (f_e * P_e).sum()

        return topk_w, topk_i, lb_loss


# ══════════════════════════════════════════════════════════════════════════════
# 4.  MGTU Expert  (used inside MoE)
# ══════════════════════════════════════════════════════════════════════════════

class MGTUExpert(nn.Module):
    """
    Lightweight FFN expert whose activation is replaced by a multi-scale
    Tanh gate from MGTU.

    Structure:
        h     = up_proj(x)           # expand to d_ff
        gate  = MGTU(h)              # multi-scale gate on the hidden repr
        h     = h ⊙ gate             # gated intermediate activation
        out   = down_proj(h)         # project back to d_model

    Different experts are instantiated with different scale tuples so each
    expert learns to specialise in patterns at a particular temporal resolution.

    Args:
        d_model  : input/output feature dimension
        d_ff     : hidden (feed-forward) dimension
        scales   : kernel sizes for this expert's MGTU
        dropout  : dropout after output projection
    """

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        scales: tuple = (1, 3),
        dropout: float = 0.0,
    ):
        super().__init__()
        self.up   = nn.Linear(d_model, d_ff)
        self.mgtu = MultiScaleGatedTanhUnit(d_ff, scales, dropout)
        self.down = nn.Linear(d_ff, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x : [B, L, D]  →  [B, L, D]"""
        h = self.up(x)             # [B, L, d_ff]
        h = h * self.mgtu(h)       # multi-scale Tanh gating
        return self.drop(self.down(h))


# ══════════════════════════════════════════════════════════════════════════════
# 5.  JMamba-MoE Layer  (dual-branch: shared MGTMamba + sparse MGTU-MoE)
# ══════════════════════════════════════════════════════════════════════════════

# Each expert gets a different scale set to encourage heterogeneous receptive
# fields; the list cycles if num_experts > 8.
_EXPERT_SCALE_SETS = [
    (1,),          # pure point-wise  (no local context)
    (3,),          # short range
    (5,),          # medium range
    (7,),          # longer range
    (1, 3),        # point + short
    (3, 5),        # short + medium
    (1, 5),        # skip scale
    (1, 3, 5, 7),  # all scales (rich but heavier)
]


class JMambaMoELayer(nn.Module):
    """
    JMamba-style layer combining a shared MGTMamba backbone with a sparse
    MGTU-expert MoE, following the dual-branch design of JMamba.

    Architecture:
    ┌────────────────────────────────────────────────────────────────────────┐
    │                                                                        │
    │  Branch A ── LayerNorm ──► MGTMamba ──────────────────────────────►─┐ │
    │                                                                      │ │
    │  x ─────┤                                              α·A + (1-α)·B├─► out
    │                                                                      │ │
    │  Branch B ── LayerNorm ──► TopKRouter ──► MGTU Experts ──► sum ──►─┘ │
    │                                                                        │
    └────────────────────────────────────────────────────────────────────────┘

    • Branch A (MGTMamba) captures long-range sequential dependencies with
      multi-scale gating.
    • Branch B (MoE) selects 2 of N specialised MGTU experts per token,
      enabling adaptive, parameter-efficient local feature extraction.
    • α is a learnable scalar (sigmoid-activated) initialised at 0.5,
      letting the model learn the optimal branch balance per layer.
    • Both branches share the same residual from x, which is added inside
      MGTMamba (Branch A) and explicitly in Branch B.

    Args:
        d_model          : feature dimension
        d_state          : Mamba SSM state expansion
        d_ff             : expert hidden dimension (default: 4 × d_model)
        num_experts      : total number of MGTU experts in the MoE pool
        top_k            : how many experts to activate per token
        mamba_scales     : MGTU scale set for the shared MGTMamba branch
        expert_scale_sets: list of per-expert scale tuples; auto-assigned
                           from _EXPERT_SCALE_SETS if None
        dropout          : dropout probability applied throughout
    """

    def __init__(
        self,
        d_model: int,
        d_state: int = 16,
        d_ff: int = None,
        num_experts: int = 8,
        top_k: int = 2,
        mamba_scales: tuple = (1, 3, 5, 7),
        expert_scale_sets: list = None,
        dropout: float = 0.0,
    ):
        super().__init__()
        d_ff = d_ff or 4 * d_model

        # ── Branch A: shared MGTMamba ─────────────────────────────────────
        self.norm_a    = nn.LayerNorm(d_model)
        self.mgt_mamba = MGTMamba(d_model, d_state, mamba_scales, dropout)

        # ── Branch B: sparse MoE of MGTU experts ─────────────────────────
        self.norm_b  = nn.LayerNorm(d_model)
        self.router  = TopKRouter(d_model, num_experts, top_k)

        if expert_scale_sets is None:
            expert_scale_sets = [
                _EXPERT_SCALE_SETS[i % len(_EXPERT_SCALE_SETS)]
                for i in range(num_experts)
            ]
        self.experts  = nn.ModuleList([
            MGTUExpert(d_model, d_ff, expert_scale_sets[i], dropout)
            for i in range(num_experts)
        ])
        self.top_k    = top_k
        self.num_e    = num_experts

        # ── Learnable branch fusion weight α ─────────────────────────────
        # sigmoid(alpha_raw) ∈ (0,1); init → 0.5 at alpha_raw = 0
        self.alpha_raw = nn.Parameter(torch.zeros(1))
        self.drop      = nn.Dropout(dropout)

    # ── MoE token dispatch (vectorised over experts) ──────────────────────
    def _dispatch(self, x: torch.Tensor):
        """
        Dispatches each token to its top-k experts, computes weighted sum.

        Args:
            x : Tensor [B, L, D]  (pre-normalised)
        Returns:
            out     : Tensor [B, L, D]
            lb_loss : scalar load-balancing loss
        """
        B, L, D = x.shape
        weights, indices, lb = self.router(x)        # [B,L,k], [B,L,k], scalar

        x_flat  = x.reshape(B * L, D)               # [T, D]
        out_flat = torch.zeros_like(x_flat)          # accumulator

        for k in range(self.top_k):
            idx = indices[..., k].reshape(B * L)    # [T]  expert index per token
            w   = weights[..., k].reshape(B * L, 1) # [T, 1] routing weight

            for e, expert in enumerate(self.experts):
                mask = (idx == e)                    # boolean [T]
                if not mask.any():
                    continue
                # Experts expect [B, L, D]; wrap selected tokens as [1, T_e, D]
                e_in  = x_flat[mask].unsqueeze(0)   # [1, T_e, D]
                e_out = expert(e_in).squeeze(0)      # [T_e, D]
                out_flat[mask] = out_flat[mask] + w[mask] * e_out

        return out_flat.reshape(B, L, D), lb

    # ── Forward ───────────────────────────────────────────────────────────
    def forward(self, x: torch.Tensor):
        """
        Args:
            x : Tensor [B, L, D]
        Returns:
            out     : Tensor [B, L, D]
            lb_loss : scalar Tensor (add to training loss × aux_weight)
        """
        # Branch A  —  MGTMamba (residual included inside MGTMamba)
        branch_a = self.mgt_mamba(self.norm_a(x))   # [B, L, D]
        branch_a = x + branch_a  # outer residual (norm_a consumed the inner one)

        # Wait — MGTMamba already does  x + drop(out)  internally with its own
        # residual.  When we feed  norm_a(x)  in, the internal residual adds
        # norm_a(x) back — not the original x.  To preserve the true residual
        # we do: feed raw x → MGTMamba handles its own norm+residual.
        # Redefine:
        branch_a = self.mgt_mamba(x)                 # [B, L, D], has residual

        # Branch B  —  MoE with MGTU experts
        x_norm_b = self.norm_b(x)
        moe_out, lb_loss = self._dispatch(x_norm_b)
        branch_b = x + self.drop(moe_out)            # explicit residual

        # Learnable fusion
        alpha   = torch.sigmoid(self.alpha_raw)      # ∈ (0, 1)
        out     = alpha * branch_a + (1.0 - alpha) * branch_b
        return out, lb_loss


# ══════════════════════════════════════════════════════════════════════════════
# 6.  JMambaMoEForecast  –  full forecasting model
# ══════════════════════════════════════════════════════════════════════════════

class JMambaMoEForecast(nn.Module):
    """
    Full multivariate time-series forecasting model built from JMambaMoELayers.

    Follows the iTransformer / MambaClimateNet **inverted-variate** convention:
        • Each variate (sensor/channel) is treated as one token.
        • The token embedding is computed along the time axis (seq_len → d_model).

    Pipeline:
        x [B, L, N]
          ──► input_proj [B, N, d_model]          (embed each variate)
          ──► stack of JMambaMoELayers
          ──► LayerNorm
          ──► projector  [B, N, pred_len]
          ──► permute    [B, pred_len, N]

    Args:
        configs : namespace / SimpleNamespace with fields:
            seq_len, pred_len, enc_in       – data dimensions
            d_model, d_state, d_ff          – model size
            e_layers                        – number of JMambaMoE layers
            num_experts, top_k              – MoE settings
            mamba_scales                    – tuple, e.g. (1,3,5,7)
            dropout                         – dropout rate
            use_norm                        – bool, reversible instance norm
            aux_loss_weight                 – weight for load-balancing loss
    """

    def __init__(self, configs):
        super().__init__()
        self.seq_len         = configs.seq_len
        self.pred_len        = configs.pred_len
        self.use_norm        = getattr(configs, 'use_norm', True)
        self.aux_loss_weight = getattr(configs, 'aux_loss_weight', 1e-2)

        # ── Variate embedding (inverted: time-axis → d_model) ────────────
        self.input_proj = nn.Linear(configs.seq_len, configs.d_model)

        # ── Stack of JMambaMoE layers ─────────────────────────────────────
        mamba_scales = getattr(configs, 'mamba_scales', (1, 3, 5, 7))
        self.layers = nn.ModuleList([
            JMambaMoELayer(
                d_model         = configs.d_model,
                d_state         = configs.d_state,
                d_ff            = getattr(configs, 'd_ff', 4 * configs.d_model),
                num_experts     = configs.num_experts,
                top_k           = configs.top_k,
                mamba_scales    = mamba_scales,
                expert_scale_sets = None,   # auto-assigned
                dropout         = configs.dropout,
            )
            for _ in range(configs.e_layers)
        ])

        self.norm      = nn.LayerNorm(configs.d_model)
        self.projector = nn.Linear(configs.d_model, configs.pred_len, bias=True)

    # ── Instance normalisation helpers ────────────────────────────────────
    def _norm(self, x):
        """Reversible instance norm (mean/std over time axis)."""
        means = x.mean(1, keepdim=True).detach()
        x     = x - means
        stdev = torch.sqrt(
            torch.var(x, dim=1, keepdim=True, unbiased=False) + 1e-5
        )
        x = x / stdev
        return x, means, stdev

    def _denorm(self, x, means, stdev):
        x = x * stdev[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1)
        x = x + means[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1)
        return x

    # ── Forward ───────────────────────────────────────────────────────────
    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None,
                mask=None):
        """
        Args:
            x_enc : Tensor [B, L, N]   (batch, seq_len, num_variates)
        Returns:
            dec_out  : Tensor [B, pred_len, N]
            lb_total : scalar Tensor – total load-balancing loss
                       (multiply by aux_loss_weight and add to CE/MSE loss)
        """
        B, L, N = x_enc.shape

        # Optional reversible instance normalisation
        if self.use_norm:
            x_enc, means, stdev = self._norm(x_enc)

        # Inverted-variate embedding: [B, L, N] → [B, N, d_model]
        # Transpose so variates become the sequence dimension
        enc = self.input_proj(x_enc.permute(0, 2, 1))   # [B, N, d_model]

        # Stack of JMambaMoE layers
        lb_total = torch.zeros(1, device=x_enc.device)
        for layer in self.layers:
            enc, lb = layer(enc)
            lb_total = lb_total + lb
        lb_total = lb_total / len(self.layers)

        enc = self.norm(enc)                             # [B, N, d_model]

        # Project to prediction horizon: [B, N, pred_len] → [B, pred_len, N]
        dec_out = self.projector(enc).permute(0, 2, 1)[:, :, :N]

        # De-normalise
        if self.use_norm:
            dec_out = self._denorm(dec_out, means, stdev)

        return dec_out, lb_total * self.aux_loss_weight


Model = JMambaMoEForecast

# ══════════════════════════════════════════════════════════════════════════════
# Quick smoke-test
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    from types import SimpleNamespace

    cfg = SimpleNamespace(
        seq_len          = 96,
        pred_len         = 48,
        enc_in           = 7,      # number of variates
        d_model          = 64,
        d_state          = 16,
        d_ff             = 256,
        e_layers         = 3,
        num_experts      = 8,
        top_k            = 2,
        mamba_scales     = (1, 3, 5, 7),
        dropout          = 0.1,
        use_norm         = True,
        aux_loss_weight  = 1e-2,
    )

    model = JMambaMoEForecast(cfg)
    total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters : {total:,}")

    x   = torch.randn(4, cfg.seq_len, cfg.enc_in)
    out, lb = model(x)
    print(f"Input  shape : {x.shape}")
    print(f"Output shape : {out.shape}")
    print(f"LB loss      : {lb.item():.6f}")

    # Confirm shapes
    assert out.shape == (4, cfg.pred_len, cfg.enc_in), "Output shape mismatch!"
    print("All checks passed ✓")
