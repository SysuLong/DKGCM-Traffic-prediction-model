import argparse
import json
import os
import random
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.fft import rfft
from torch.utils.data import DataLoader
from tslearn.clustering import TimeSeriesKMeans
from mamba_ssm import Mamba

sys.path.insert(0, r"D:\lsq\gemini\GITS_revision\experiments")
from run_benchmark import set_seed, load_dataset, compute_horizon_metrics, STGCNLayer, FourierAttentionEmbedding


# =============================================================================
# Plug-and-Play Module 1: RMSNorm (preserves FFT DC/magnitude energy)
# =============================================================================
class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight


# =============================================================================
# Plug-and-Play Module 2: FiLM (Feature-wise Linear Modulation)
# =============================================================================
class FiLMModulation(nn.Module):
    """Zero-initialized FiLM: y = (1 + gamma(cond)) * norm(x) + beta(cond)."""
    def __init__(self, d_model, cond_dim):
        super().__init__()
        self.norm = RMSNorm(d_model)
        self.proj = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cond_dim, 2 * d_model),
        )
        nn.init.zeros_(self.proj[-1].weight)
        nn.init.zeros_(self.proj[-1].bias)

    def forward(self, x, cond):
        gamma, beta = self.proj(cond).chunk(2, dim=-1)
        return (1.0 + gamma) * self.norm(x) + beta


# =============================================================================
# Plug-and-Play Module 3: Muon Optimizer (Newton-Schulz Orthogonalized Momentum)
# =============================================================================
class MuonAdamW(torch.optim.Optimizer):
    """Hybrid Muon (for 2D weight matrices) + AdamW (for 1D/embeddings/biases)."""
    def __init__(self, params, lr=1e-3, muon_lr=5e-3, momentum=0.95, weight_decay=1e-4, ns_steps=5):
        muon_params, adam_params = [], []
        for p in params:
            if not p.requires_grad:
                continue
            if p.ndim == 2 and min(p.shape) >= 16:
                muon_params.append(p)
            else:
                adam_params.append(p)
        self.muon_params = muon_params
        self.adam_opt = torch.optim.AdamW(adam_params, lr=lr, weight_decay=weight_decay)
        self.muon_lr = muon_lr
        self.momentum = momentum
        self.weight_decay = weight_decay
        self.ns_steps = ns_steps
        self.bufs = {id(p): torch.zeros_like(p) for p in muon_params}
        self.param_groups = self.adam_opt.param_groups  # for scheduler compatibility

    @staticmethod
    def _newton_schulz(G, steps=5):
        a, b, c = (3.4445, -4.7750, 2.0315)
        X = G.bfloat16()
        transposed = False
        if X.size(0) > X.size(1):
            X = X.T
            transposed = True
        X = X / (X.norm() + 1e-7)
        for _ in range(steps):
            A = X @ X.T
            B = b * A + c * (A @ A)
            X = a * X + B @ X
        if transposed:
            X = X.T
        return X.to(G.dtype)

    def zero_grad(self, set_to_none=True):
        self.adam_opt.zero_grad(set_to_none=set_to_none)
        for p in self.muon_params:
            if p.grad is not None:
                p.grad = None if set_to_none else p.grad.zero_()

    @torch.no_grad()
    def step(self):
        self.adam_opt.step()
        scale_lr = self.adam_opt.param_groups[0]["lr"] / 1e-3 * self.muon_lr
        for p in self.muon_params:
            if p.grad is None:
                continue
            g = p.grad
            buf = self.bufs[id(p)]
            buf.mul_(self.momentum).add_(g)
            g_orth = self._newton_schulz(g + self.momentum * buf, steps=self.ns_steps)
            p.mul_(1.0 - scale_lr * self.weight_decay)
            p.add_(g_orth, alpha=-scale_lr * max(1.0, p.size(0) / p.size(1)) ** 0.5)


# =============================================================================
# Enhanced FBMamba Block with RMSNorm + FiLM
# =============================================================================
class FiLMBiMambaBlock(nn.Module):
    def __init__(self, d_model, cond_dim, d_state=16, dropout=0.1):
        super().__init__()
        self.film1 = FiLMModulation(d_model, cond_dim)
        self.mamba_f = Mamba(d_model=d_model, d_state=d_state, d_conv=2, expand=1)
        self.mamba_b = Mamba(d_model=d_model, d_state=d_state, d_conv=2, expand=1)
        self.film2 = FiLMModulation(d_model, cond_dim)
        # SwiGLU FFN
        d_ff = 2 * d_model
        self.w12 = nn.Linear(d_model, 2 * d_ff)
        self.w3 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, cond):
        h = self.film1(x, cond)
        y = self.mamba_f(h) + self.mamba_b(h.flip(dims=[1])).flip(dims=[1])
        x = x + self.dropout(y)
        h2 = self.film2(x, cond)
        u, v = self.w12(h2).chunk(2, dim=-1)
        x = x + self.dropout(self.w3(F.silu(u) * v))
        return x


class EnhancedDKGCMClusterModel(nn.Module):
    """
    DKGCM enhanced with:
    - No RevIN (global z-score preserves traffic magnitude/slope)
    - RMSNorm (preserves FFT spectral DC energy)
    - Spatio-Temporal FiLM (modulates FFT & BiMamba with full tod/dow/node identity)
    - Optional Multi-Scale Lead-Lag Temporal Conv (LIFT-inspired)
    """
    def __init__(self, num_nodes, seq_len, pred_len, adj_matrix, steps_per_day=288,
                 d_model=192, gcn_hidden=64, num_layers=2, dropout=0.15, use_leadlag=False):
        super().__init__()
        L = self._compute_laplacian(adj_matrix)
        self.register_buffer("L", L)
        self.use_leadlag = use_leadlag

        # Optional multi-scale dilated temporal conv (captures local lead-lag waves)
        if use_leadlag:
            self.ll_conv1 = nn.Conv1d(1, 8, kernel_size=3, padding=1)
            self.ll_conv2 = nn.Conv1d(1, 8, kernel_size=5, padding=2)
            self.ll_fuse = nn.Linear(16 * seq_len, seq_len)

        self.stgcn = STGCNLayer(seq_len, gcn_hidden, K=3)
        self.fft_embed = FourierAttentionEmbedding(seq_len, d_model, dropout=dropout)

        # Rich spatio-temporal conditioning vector for FiLM (same inputs as STID/STAEFormer)
        self.tod_emb = nn.Embedding(steps_per_day, 32)
        self.dow_emb = nn.Embedding(7, 16)
        self.node_emb = nn.Parameter(torch.randn(1, num_nodes, 48) * 0.02)
        cond_dim = 32 + 16 + 48

        self.input_film = FiLMModulation(d_model, cond_dim)
        self.blocks = nn.ModuleList([
            FiLMBiMambaBlock(d_model, cond_dim, d_state=16, dropout=dropout)
            for _ in range(num_layers)
        ])
        self.final_film = FiLMModulation(d_model, cond_dim)
        self.out_proj = nn.Sequential(
            nn.Linear(d_model + cond_dim, d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, pred_len),
        )
        self.res_proj = nn.Linear(seq_len, pred_len)
        self.policy_head = nn.Linear(d_model, 1)

    @staticmethod
    def _compute_laplacian(adj):
        A = torch.tensor(adj, dtype=torch.float32)
        A = A + torch.eye(A.size(0))
        deg = A.sum(dim=1)
        d_inv_sqrt = torch.pow(deg.clamp(min=1e-6), -0.5)
        D_inv_sqrt = torch.diag(d_inv_sqrt)
        return torch.eye(A.size(0)) - D_inv_sqrt @ A @ D_inv_sqrt

    def forward(self, x_flow, tod_idx, dow_idx):
        # x_flow: (B, L, N_c)
        B, L_in, N_c = x_flow.shape
        x_bnl = x_flow.permute(0, 2, 1)  # (B, N_c, L)

        if self.use_leadlag:
            xf = x_bnl.reshape(B * N_c, 1, L_in)
            c1 = F.gelu(self.ll_conv1(xf))
            c2 = F.gelu(self.ll_conv2(xf))
            ll = self.ll_fuse(torch.cat([c1, c2], dim=1).reshape(B, N_c, -1))
            x_bnl = x_bnl + 0.3 * ll

        x_gcn = x_bnl + self.stgcn(self.L, x_bnl)
        h = self.fft_embed(x_gcn)  # (B, N_c, d_model)

        t_emb = self.tod_emb(tod_idx).unsqueeze(1).expand(-1, N_c, -1)
        d_emb = self.dow_emb(dow_idx).unsqueeze(1).expand(-1, N_c, -1)
        n_emb = self.node_emb.expand(B, -1, -1)
        cond = torch.cat([t_emb, d_emb, n_emb], dim=-1)  # (B, N_c, cond_dim)

        h = self.input_film(h, cond)
        for blk in self.blocks:
            h = blk(h, cond)
        h = self.final_film(h, cond)

        pred = self.out_proj(torch.cat([h, cond], dim=-1)) + self.res_proj(x_bnl)
        policy_score = torch.sigmoid(self.policy_head(h.mean(dim=1)))
        return pred.permute(0, 2, 1), policy_score


def run_enhanced(dataset, variant, gpu, seeds, epochs=80, batch_size=64, d_model=192, n_clusters=5):
    device = torch.device(f"cuda:{gpu}")
    raw_2d, adj, steps_per_day = load_dataset(dataset)
    T, N = raw_2d.shape
    t_train = int(T * 0.8)
    t_val = int(T * 0.9)

    mean = float(raw_2d[:t_train].mean())
    std = float(raw_2d[:t_train].std()) + 1e-6
    norm_all = ((raw_2d - mean) / std).astype(np.float32)

    # Leakage-free offline DTW-K-means on training daily profile
    n_days = t_train // steps_per_day
    daily_profile = norm_all[: n_days * steps_per_day].reshape(n_days, steps_per_day, N).mean(axis=0)
    stride = max(1, steps_per_day // 96)
    X_cluster = daily_profile[::stride].T[:, :, np.newaxis]
    labels = TimeSeriesKMeans(n_clusters=n_clusters, metric="dtw", max_iter=10, random_state=0).fit_predict(X_cluster)

    tod_all = (np.arange(T) % steps_per_day).astype(np.int64)
    dow_all = ((np.arange(T) // steps_per_day) % 7).astype(np.int64)

    use_muon = "muon" in variant
    use_leadlag = "leadlag" in variant
    seq_len, pred_len = 12, 12
    epsilon, tau = 0.3, 0.02

    out_dir = r"D:\lsq\gemini\GITS_revision\experiments\results_v2"
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{dataset}_{variant}.json")

    per_seed = {}
    if os.path.exists(out_path):
        with open(out_path, "r", encoding="utf-8") as f:
            per_seed = json.load(f).get("per_seed", {})

    t0 = time.time()
    for sd in seeds:
        if str(sd) in per_seed:
            print(f"[{dataset} | {variant} | seed={sd}] SKIPPED", flush=True)
            continue
        set_seed(sd)
        all_preds, all_trues = [], []
        for c in range(n_clusters):
            c_idx = np.where(labels == c)[0]
            if len(c_idx) == 0:
                continue
            sub_data = norm_all[:, c_idx]
            sub_adj = adj[np.ix_(c_idx, c_idx)]

            def make_loader(s_idx, e_idx, shuffle):
                xs, ys, tods, dows = [], [], [], []
                for t in range(s_idx, e_idx - seq_len - pred_len + 1):
                    xs.append(sub_data[t : t + seq_len])
                    ys.append(sub_data[t + seq_len : t + seq_len + pred_len])
                    tods.append(tod_all[t + seq_len - 1])
                    dows.append(dow_all[t + seq_len - 1])
                ds = torch.utils.data.TensorDataset(
                    torch.from_numpy(np.array(xs, dtype=np.float32)),
                    torch.from_numpy(np.array(ys, dtype=np.float32)),
                    torch.from_numpy(np.array(tods, dtype=np.int64)),
                    torch.from_numpy(np.array(dows, dtype=np.int64)),
                )
                return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)

            tr_l = make_loader(0, t_train, True)
            va_l = make_loader(t_train, t_val, False)
            te_l = make_loader(t_val, T, False)

            model = EnhancedDKGCMClusterModel(
                len(c_idx), seq_len, pred_len, sub_adj, steps_per_day=steps_per_day,
                d_model=d_model, num_layers=2, dropout=0.15, use_leadlag=use_leadlag
            ).to(device)

            if use_muon:
                opt = MuonAdamW(model.parameters(), lr=1.5e-3, muon_lr=4e-3, weight_decay=1e-4)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt.adam_opt, T_max=epochs)
            else:
                opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

            best_val, best_state, bad = float("inf"), None, 0
            for ep in range(epochs):
                model.train()
                for xb, yb, tb, db in tr_l:
                    xb, yb, tb, db = xb.to(device), yb.to(device), tb.to(device), db.to(device)
                    opt.zero_grad()
                    pred, pi_new = model(xb, tb, db)
                    loss_mae = F.l1_loss(pred, yb)
                    rewards = -torch.abs(pred.detach() - yb).mean(dim=(1, 2))
                    adv = (rewards - rewards.mean()) / (rewards.std() + 1e-6)
                    r_t = pi_new.squeeze(-1) / 0.5
                    r_clip = torch.clamp(r_t, 1.0 - epsilon, 1.0 + epsilon)
                    loss = loss_mae + tau * (-torch.min(r_t * adv, r_clip * adv).mean())
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                sched.step()

                model.eval()
                vl = 0.0
                with torch.no_grad():
                    for xb, yb, tb, db in va_l:
                        p, _ = model(xb.to(device), tb.to(device), db.to(device))
                        vl += F.l1_loss(p, yb.to(device)).item() * xb.size(0)
                vl /= len(va_l.dataset)
                if vl < best_val - 1e-4:
                    best_val = vl
                    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                    bad = 0
                else:
                    bad += 1
                    if bad >= 12:
                        break

            model.load_state_dict(best_state)
            model.eval()
            cp, ct = [], []
            with torch.no_grad():
                for xb, yb, tb, db in te_l:
                    p, _ = model(xb.to(device), tb.to(device), db.to(device))
                    cp.append(p.cpu().numpy() * std + mean)
                    ct.append(yb.numpy() * std + mean)
            all_preds.append(np.concatenate(cp, axis=0))
            all_trues.append(np.concatenate(ct, axis=0))

        m = compute_horizon_metrics(np.concatenate(all_trues, axis=2), np.concatenate(all_preds, axis=2))
        per_seed[str(sd)] = m
        print(f"[{dataset} | {variant} | seed={sd}] {m}", flush=True)

        done_seeds = sorted(per_seed.keys(), key=int)
        summary = {}
        for h in ("@3", "@6", "@9", "@12"):
            maes = [per_seed[s][h]["MAE"] for s in done_seeds]
            rmses = [per_seed[s][h]["RMSE"] for s in done_seeds]
            summary[h] = {
                "MAE_mean": round(float(np.mean(maes)), 4),
                "MAE_std": round(float(np.std(maes)), 4),
                "RMSE_mean": round(float(np.mean(rmses)), 4),
                "RMSE_std": round(float(np.std(rmses)), 4),
            }
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump({"dataset": dataset, "variant": variant, "seeds": [int(s) for s in done_seeds],
                       "elapsed_sec": round(time.time() - t0, 1), "per_seed": per_seed, "summary": summary}, f, indent=2)
    print(f"DONE {out_path} in {round(time.time() - t0, 1)}s", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    p.add_argument("--variant", required=True)
    p.add_argument("--gpu", type=int, default=2)
    p.add_argument("--seeds", type=str, default="0")
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--d_model", type=int, default=192)
    args = p.parse_args()
    run_enhanced(args.dataset, args.variant, args.gpu, [int(s) for s in args.seeds.split(",")],
                 epochs=args.epochs, batch_size=args.batch_size, d_model=args.d_model)
