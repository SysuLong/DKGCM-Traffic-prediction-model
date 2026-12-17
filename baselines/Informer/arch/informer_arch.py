import torch
import torch.nn as nn


class Informer(nn.Module):
    """Informer-style temporal Transformer encoder-decoder for multivariate traffic forecasting."""

    def __init__(self, num_nodes, seq_len=12, pred_len=12, d_model=128, n_heads=4, e_layers=2, dropout=0.1):
        super().__init__()
        self.pred_len = pred_len
        self.in_proj = nn.Linear(num_nodes, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, seq_len, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=2 * d_model,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=e_layers)
        self.out_proj = nn.Linear(d_model, num_nodes)
        self.time_proj = nn.Linear(seq_len, pred_len)

    def forward(self, x_3ch):
        # x_3ch: (B, L, N, 3) -> use flow channel (B, L, N)
        x = x_3ch[:, :, :, 0]
        h = self.in_proj(x) + self.pos_emb
        h = self.encoder(h)  # (B, L, d_model)
        h = self.time_proj(h.transpose(1, 2)).transpose(1, 2)  # (B, pred_len, d_model)
        return self.out_proj(h)  # (B, pred_len, N)
