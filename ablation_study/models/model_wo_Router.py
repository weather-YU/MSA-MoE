"""
model_wo_Router.py
═════════════════════════════════════════════════════════════════════════════
Ablation Variant: wo_Router (Without Dynamic Routing)

This module defines the 'wo_Router' variant where the dynamic routing mechanism 
is replaced with a uniform static routing strategy. All selected experts receive 
equal weights, effectively removing the content-based gating logic.

Optimizations:
- Robust import path handling.
- Simplified Load Balancing Loss (since probabilities are constant).
- Explicit handling of top-k selection to ensure stability.
"""

import sys
import os
import torch
import torch.nn as nn
import torch.nn.functional as F

# ── Robust Path Setup ──────────────────────────────────────────────────────
current_file_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(current_file_dir))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# ── Imports ────────────────────────────────────────────────────────────────
try:
    from model.MGTUMamba_JMoE import (
        JMambaMoELayer, 
        JMambaMoEForecast, 
        TopKRouter
    )
    print("[Info] Successfully imported base components from model.MGTUMamba_JMoE")
except ImportError as e:
    raise ImportError(f"Failed to import MGTUMamba_JMoE components. Error: {e}")

try:
    from mamba_ssm import Mamba
except ImportError:
    raise ImportError("mamba_ssm is not installed.")


# ══════════════════════════════════════════════════════════════════════════════
# Ablation Component: Uniform Router
# ══════════════════════════════════════════════════════════════════════════════

class TopKRouter_Uniform(TopKRouter):
    """
    Uniform Router: Assigns equal probability to all experts.
    The top-k selection is still performed to maintain the sparse MoE structure,
    but the weights are static (1/k for each selected expert).
    """
    def forward(self, x: torch.Tensor):
        # x: [B, L, D]
        B, L, _ = x.shape
        
        # Generate dummy logits just to get indices if we want random selection,
        # or fixed indices if we want deterministic. 
        # Here we keep the original gate's output for index selection to preserve 
        # some diversity in which experts are "active", but ignore their magnitude.
        logits = self.gate(x)
        
        # Get top-k indices based on logits (to simulate which experts *would* be chosen)
        # This ensures different inputs might still activate different expert slots, 
        # but without weighting them by importance.
        _, topk_i = logits.topk(self.top_k, dim=-1)
        
        # Assign uniform weights: 1 / top_k
        topk_w = torch.ones_like(topk_i, dtype=torch.float32) / self.top_k
        
        # Load Balancing Loss:
        # Since weights are uniform and independent of input content, 
        # traditional auxiliary loss is less meaningful. 
        # We return 0 to avoid interfering with training gradients.
        lb_loss = torch.tensor(0.0, device=x.device)
        
        return topk_w, topk_i, lb_loss


# ══════════════════════════════════════════════════════════════════════════════
# Ablation Layer: wo_Router
# ══════════════════════════════════════════════════════════════════════════════

class JMambaMoELayer_wo_Router(JMambaMoELayer):
    """
    Layer with Uniform Router.
    Replaces the dynamic router with the static uniform router.
    """
    def __init__(self, *args, **kwargs):
        # Initialize parent class to get all standard components (Mamba, Experts, etc.)
        super().__init__(*args, **kwargs)
        
        # Replace the router with the uniform version
        # Note: We need to pass the same parameters as the original router
        d_model = kwargs['d_model']
        num_experts = kwargs['num_experts']
        top_k = kwargs['top_k']
        
        self.router = TopKRouter_Uniform(d_model, num_experts, top_k)
        
        # Optional: Freeze the gate parameters since they are no longer used for weighting
        # This can save memory and computation, but keeping them trainable doesn't hurt 
        # if lb_loss is 0. For strict ablation, we might freeze them.
        for param in self.router.gate.parameters():
            param.requires_grad = False

    def forward(self, x: torch.Tensor):
        # Reuse the parent's forward logic, which calls self.router
        # The only difference is that self.router now returns uniform weights
        return super().forward(x)


# ══════════════════════════════════════════════════════════════════════════════
# Full Model: wo_Router
# ══════════════════════════════════════════════════════════════════════════════

class JMambaMoEForecast_wo_Router(JMambaMoEForecast):
    """
    Full Forecasting Model with Uniform Routing.
    """
    def __init__(self, configs):
        # Initialize parent to set up projections and norms
        super().__init__(configs)
        
        # Replace layers with the ablated version
        self.layers = nn.ModuleList([
            JMambaMoELayer_wo_Router(
                d_model     = configs.d_model,
                d_state     = configs.d_state,
                d_ff        = getattr(configs, 'd_ff', 4 * configs.d_model),
                num_experts = configs.num_experts,
                top_k       = configs.top_k,
                dropout     = configs.dropout,
            )
            for _ in range(configs.e_layers)
        ])

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        # Reuse parent forward logic
        return super().forward(x_enc, x_mark_enc, x_dec, x_mark_dec, mask)


# Expose as Model
Model = JMambaMoEForecast_wo_Router

if __name__ == '__main__':
    print("wo_Router module loaded successfully.")
    print(f"Model class: {Model}")