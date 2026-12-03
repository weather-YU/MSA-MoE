import torch.nn as nn

class iTransformer_Baseline(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.enc_in = configs.enc_in
        self.d_model = configs.d_model
        
        self.enc_embedding = nn.Linear(configs.seq_len, configs.d_model)
        # 标准 Transformer Encoder 层
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=configs.d_model, nhead=8, 
            dim_feedforward=configs.d_ff, dropout=configs.dropout, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=configs.e_layers)
        self.projector = nn.Linear(configs.d_model, configs.pred_len)

    def forward(self, x):
        # x: [B, L, N]
        B, L, N = x.shape
        x = x.permute(0, 2, 1) # [B, N, L]
        enc_out = self.enc_embedding(x) # [B, N, D]
        enc_out = self.encoder(enc_out) # [B, N, D]
        dec_out = self.projector(enc_out) # [B, N, P]
        return dec_out.permute(0, 2, 1) # [B, P, N]
