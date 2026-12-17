import argparse
import json
import math
import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from mamba_ssm import Mamba

EXP_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(EXP_DIR)
sys.path.insert(0, EXP_DIR)
sys.path.insert(0, REPO_ROOT)

from run_benchmark import (
    set_seed, load_dataset, build_3ch_features, WindowDataset,
    compute_horizon_metrics, STGCNLayer, BiMambaEncoderLayer,
)
from baselines.DCRNN.arch import DCRNN
from baselines.MTGNN.arch import MTGNN
from baselines.AGCRN.arch import AGCRN


class InformerBaseline(nn.Module):
    """Informer-style temporal Transformer encoder-decoder for multivariate traffic forecasting."""
    def __init__(self, num_nodes, seq_len=12, pred_len=12, d_model=128, n_heads=4, e_layers=2, dropout=0.1):
        super().__init__()
        self.pred_len = pred_len
        self.in_proj = nn.Linear(num_nodes, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, seq_len, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=2 * d_model,
            dropout=dropout, activation="gelu", batch_first=True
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


class iTransformerBaseline(nn.Module):
    """iTransformer (ICLR 2024): inverted variate-token self-attention + FFN."""
    def __init__(self, num_nodes, seq_len=12, pred_len=12, d_model=128, n_heads=4, e_layers=2, dropout=0.1):
        super().__init__()
        self.in_proj = nn.Linear(seq_len, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=2 * d_model,
            dropout=dropout, activation="gelu", batch_first=True
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=e_layers)
        self.out_proj = nn.Linear(d_model, pred_len)

    def forward(self, x_3ch):
        # x_3ch: (B, L, N, 3) -> (B, N, L)
        x = x_3ch[:, :, :, 0].permute(0, 2, 1)
        h = self.in_proj(x)  # (B, N, d_model)
        h = self.encoder(h)  # (B, N, d_model)
        return self.out_proj(h).permute(0, 2, 1)  # (B, pred_len, N)


class MGCNBaseline(nn.Module):
    """MGCN (KBS 2025): Chebyshev GCN on full road graph + Inverted Bidirectional Mamba."""
    def __init__(self, num_nodes, seq_len, pred_len, adj, d_model=128, dropout=0.1):
        super().__init__()
        A = torch.tensor(adj, dtype=torch.float32) + torch.eye(num_nodes)
        deg = A.sum(dim=1)
        d_inv_sqrt = torch.pow(deg.clamp(min=1e-6), -0.5)
        L = torch.eye(num_nodes) - torch.diag(d_inv_sqrt) @ A @ torch.diag(d_inv_sqrt)
        self.register_buffer("L", L)
        self.gcn = STGCNLayer(seq_len, 64, K=3)
        self.in_proj = nn.Linear(seq_len, d_model)
        self.bimamba = BiMambaEncoderLayer(d_model=d_model, d_state=16, d_ff=2 * d_model, dropout=dropout)
        self.out_proj = nn.Linear(d_model, pred_len)
        self.res_proj = nn.Linear(seq_len, pred_len)

    def forward(self, x_3ch):
        x = x_3ch[:, :, :, 0].permute(0, 2, 1)  # (B, N, L)
        xg = x + self.gcn(self.L, x)
        h = self.bimamba(self.in_proj(xg))
        return (self.out_proj(h) + self.res_proj(x)).permute(0, 2, 1)


def build_extra_model(model_name, num_nodes, seq_len, pred_len, adj, device):
    if model_name == "Informer":
        return InformerBaseline(num_nodes, seq_len, pred_len, d_model=128, n_heads=4, e_layers=2).to(device), "custom"
    elif model_name == "iTransformer":
        return iTransformerBaseline(num_nodes, seq_len, pred_len, d_model=128, n_heads=4, e_layers=2).to(device), "custom"
    elif model_name == "MGCN":
        return MGCNBaseline(num_nodes, seq_len, pred_len, adj, d_model=128).to(device), "custom"
    elif model_name == "AGCRN":
        return AGCRN(
            num_nodes=num_nodes, input_dim=1, rnn_units=64, output_dim=1,
            horizon=pred_len, num_layers=2, default_graph=True, embed_dim=10, cheb_k=2,
        ).to(device), "basicts_1ch"
    elif model_name == "MTGNN":
        A = adj + np.eye(num_nodes, dtype=np.float32)
        d = np.power(A.sum(1), -0.5)
        d[np.isinf(d)] = 0.0
        pre_A = torch.tensor(np.diag(d) @ A @ np.diag(d), dtype=torch.float32, device=device)
        return MTGNN(
            gcn_true=True, buildA_true=True, gcn_depth=2, num_nodes=num_nodes,
            predefined_A=pre_A, dropout=0.3, subgraph_size=min(20, num_nodes),
            node_dim=40, dilation_exponential=1, conv_channels=32, residual_channels=32,
            skip_channels=64, end_channels=128, seq_length=seq_len, in_dim=2, out_dim=pred_len, layers=3,
        ).to(device), "basicts_2ch"
    elif model_name == "DCRNN":
        A = adj + np.eye(num_nodes, dtype=np.float32)
        d_inv = np.power(A.sum(1), -1).flatten()
        d_inv[np.isinf(d_inv)] = 0.0
        P_f = np.diag(d_inv) @ A
        AT = A.T
        d_inv_t = np.power(AT.sum(1), -1).flatten()
        d_inv_t[np.isinf(d_inv_t)] = 0.0
        P_b = np.diag(d_inv_t) @ AT
        return DCRNN(
            adj_mx=[torch.tensor(P_f, dtype=torch.float32), torch.tensor(P_b, dtype=torch.float32)],
            cl_decay_steps=2000, filter_type="dual_random_walk", horizon=pred_len,
            input_dim=2, l1_decay=0, max_diffusion_step=2, num_nodes=num_nodes,
            num_rnn_layers=2, output_dim=1, rnn_units=64, seq_len=seq_len, use_curriculum_learning=True,
        ).to(device), "basicts_dcrnn"
    else:
        raise ValueError(f"Unknown model: {model_name}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--gpu", type=int, default=2)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--amp", action="store_true")
    args = p.parse_args()

    set_seed(0)
    device = torch.device(f"cuda:{args.gpu}")
    raw_2d, adj, steps_per_day = load_dataset(args.dataset)
    T, N = raw_2d.shape
    t_train, t_val = int(T * 0.8), int(T * 0.9)
    mean = float(raw_2d[:t_train].mean())
    std = float(raw_2d[:t_train].std()) + 1e-6
    data_3ch = build_3ch_features(raw_2d, mean, std, steps_per_day)

    seq_len, pred_len = 12, 12
    tr_l = DataLoader(WindowDataset(data_3ch, 0, t_train, seq_len, pred_len), batch_size=args.batch_size, shuffle=True)
    va_l = DataLoader(WindowDataset(data_3ch, t_train, t_val, seq_len, pred_len), batch_size=args.batch_size, shuffle=False)
    te_l = DataLoader(WindowDataset(data_3ch, t_val, T, seq_len, pred_len), batch_size=args.batch_size, shuffle=False)

    model, mode = build_extra_model(args.model, N, seq_len, pred_len, adj, device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    best_val, best_state, bad = float("inf"), None, 0
    t0 = time.time()
    batch_seen = 0

    def fwd(xb, yb, is_train):
        nonlocal batch_seen
        if mode == "custom":
            return model(xb)
        elif mode == "basicts_1ch":
            out = model(xb[:, :, :, :1], yb[:, :, :, :1], batch_seen, 0, is_train)
        elif mode == "basicts_2ch":
            out = model(xb[:, :, :, :2])
        elif mode == "basicts_dcrnn":
            out = model(xb[:, :, :, :2], yb[:, :, :, :2], batch_seen)
        return out[:, :, :, 0] if out.dim() == 4 else out

    for ep in range(args.epochs):
        model.train()
        for xb, yb in tr_l:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            if args.amp:
                with torch.cuda.amp.autocast(dtype=torch.bfloat16):
                    out = fwd(xb, yb, True)
                    loss = F.l1_loss(out, yb[:, :, :, 0])
            else:
                out = fwd(xb, yb, True)
                loss = F.l1_loss(out, yb[:, :, :, 0])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            batch_seen += 1
        sched.step()

        model.eval()
        vl = 0.0
        with torch.no_grad():
            for xb, yb in va_l:
                xb, yb = xb.to(device), yb.to(device)
                if args.amp:
                    with torch.cuda.amp.autocast(dtype=torch.bfloat16):
                        out = fwd(xb, yb, False)
                else:
                    out = fwd(xb, yb, False)
                vl += F.l1_loss(out.float(), yb[:, :, :, 0]).item() * xb.size(0)
        vl /= len(va_l.dataset)
        if vl < best_val - 1e-4:
            best_val = vl
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= 10:
                break

    model.load_state_dict(best_state)
    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for xb, yb in te_l:
            xb, yb = xb.to(device), yb.to(device)
            if args.amp:
                with torch.cuda.amp.autocast(dtype=torch.bfloat16):
                    out = fwd(xb, yb, False)
            else:
                out = fwd(xb, yb, False)
            preds.append(out.float().cpu().numpy() * std + mean)
            trues.append(yb[:, :, :, 0].cpu().numpy() * std + mean)

    m = compute_horizon_metrics(np.concatenate(trues, axis=0), np.concatenate(preds, axis=0))
    summary = {h: {"MAE_mean": m[h]["MAE"], "MAE_std": 0.0, "RMSE_mean": m[h]["RMSE"], "RMSE_std": 0.0} for h in m}
    out_dir = r"D:\lsq\gemini\GITS_revision\experiments\results"
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{args.dataset}_{args.model}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"dataset": args.dataset, "model": args.model, "seeds": [0], "elapsed_sec": round(time.time() - t0, 1),
                   "per_seed": {"0": m}, "summary": summary}, f, indent=2)
    print(f"DONE {out_path} in {round(time.time()-t0, 1)}s -> {m}", flush=True)


if __name__ == "__main__":
    main()
