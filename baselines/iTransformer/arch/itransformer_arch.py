import torch
import torch.nn as nn


class iTransformer(nn.Module):
    """iTransformer (ICLR 2024): inverted variate-token self-attention + FFN."""

    def __init__(self, num_nodes, seq_len=12, pred_len=12, d_model=128, n_heads=4, e_layers=2, dropout=0.1):
        super().__init__()
        self.in_proj = nn.Linear(seq_len, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=2 * d_model,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=e_layers)
        self.out_proj = nn.Linear(d_model, pred_len)

    def forward(self, x_3ch):
        # x_3ch: (B, L, N, 3) -> (B, N, L)
        x = x_3ch[:, :, :, 0].permute(0, 2, 1)
        h = self.in_proj(x)  # (B, N, d_model)
        h = self.encoder(h)  # (B, N, d_model)
        return self.out_proj(h).permute(0, 2, 1)  # (B, pred_len, N)
