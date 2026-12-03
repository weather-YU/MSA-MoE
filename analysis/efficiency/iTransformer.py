import torch
import torch.nn as nn

class Official_iTransformer_Block(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout)
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x):
        # x: [B, N, D] -> Attention 在 N 上做
        attn_out, _ = self.attn(x, x, x)
        x = self.norm1(x + attn_out)
        mlp_out = self.mlp(x)
        x = self.norm2(x + mlp_out)
        return x

class iTransformer_Official_Style(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.enc_embedding = nn.Linear(configs.seq_len, configs.d_model)
        self.layers = nn.ModuleList([
            Official_iTransformer_Block(configs.d_model, 8, configs.d_ff, configs.dropout)
            for _ in range(configs.e_layers)
        ])
        self.projector = nn.Linear(configs.d_model, configs.pred_len)

    def forward(self, x):
        B, L, N = x.shape
        x = x.permute(0, 2, 1) # [B, N, L]
        x = self.enc_embedding(x) # [B, N, D]
        for layer in self.layers:
            x = layer(x)
        x = self.projector(x) # [B, N, P]
        return x.permute(0, 2, 1)
