import torch
import torch.nn as nn
import torch.nn.functional as F
from mamba_ssm import Mamba


class ChebConv(nn.Module):
    def __init__(self, in_features, out_features, K=3):
        super().__init__()
        self.K = K
        self.linear = nn.Linear(K * in_features, out_features)

    def forward(self, x, L, lambda_max=2.0):
        Tx_0 = x
        Tx = [Tx_0]
        if self.K > 1:
            Tx_1 = (2.0 / lambda_max) * torch.einsum("nm,bmf->bnf", L, x) - Tx_0
            Tx.append(Tx_1)
            for _ in range(2, self.K):
                Tx_k = 2.0 * torch.einsum("nm,bmf->bnf", L, Tx[-1]) - Tx[-2]
                Tx.append(Tx_k)
        return self.linear(torch.cat(Tx, dim=-1))


class ChebGCNLayer(nn.Module):
    def __init__(self, seq_len, hidden_dim, K=3):
        super().__init__()
        self.graph_conv = ChebConv(seq_len, hidden_dim, K)
        self.linear = nn.Linear(hidden_dim, seq_len)

    def forward(self, L, x):
        out = F.relu(self.graph_conv(x, L))
        return self.linear(out)


class BiMambaEncoderLayer(nn.Module):
    def __init__(self, d_model, d_state=16, d_ff=None, dropout=0.1):
        super().__init__()
        d_ff = d_ff or 2 * d_model
        self.mamba_f = Mamba(d_model=d_model, d_state=d_state, d_conv=2, expand=1)
        self.mamba_b = Mamba(d_model=d_model, d_state=d_state, d_conv=2, expand=1)
        self.conv1 = nn.Conv1d(d_model, d_ff, kernel_size=1)
        self.conv2 = nn.Conv1d(d_ff, d_model, kernel_size=1)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        y_f = self.mamba_f(x)
        y_r = self.mamba_b(x.flip(dims=[1])).flip(dims=[1])
        x = self.norm1(x + y_f + y_r)
        y = self.dropout(F.gelu(self.conv1(x.transpose(-1, 1))))
        y = self.dropout(self.conv2(y).transpose(-1, 1))
        return self.norm2(x + y)


class MGCN(nn.Module):
    """MGCN (KBS 2025): Chebyshev GCN on full road graph + Inverted Bidirectional Mamba."""

    def __init__(self, num_nodes, seq_len, pred_len, adj, d_model=128, dropout=0.1):
        super().__init__()
        A = torch.tensor(adj, dtype=torch.float32) + torch.eye(num_nodes)
        deg = A.sum(dim=1)
        d_inv_sqrt = torch.pow(deg.clamp(min=1e-6), -0.5)
        L = torch.eye(num_nodes) - torch.diag(d_inv_sqrt) @ A @ torch.diag(d_inv_sqrt)
        self.register_buffer("L", L)
        self.gcn = ChebGCNLayer(seq_len, 64, K=3)
        self.in_proj = nn.Linear(seq_len, d_model)
        self.bimamba = BiMambaEncoderLayer(d_model=d_model, d_state=16, d_ff=2 * d_model, dropout=dropout)
        self.out_proj = nn.Linear(d_model, pred_len)
        self.res_proj = nn.Linear(seq_len, pred_len)

    def forward(self, x_3ch):
        x = x_3ch[:, :, :, 0].permute(0, 2, 1)  # (B, N, L)
        xg = x + self.gcn(self.L, x)
        h = self.bimamba(self.in_proj(xg))
        return (self.out_proj(h) + self.res_proj(x)).permute(0, 2, 1)
