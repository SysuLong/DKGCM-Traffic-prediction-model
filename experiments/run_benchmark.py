import argparse
import json
import os
import random
import sys
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.fft import rfft
from torch.utils.data import Dataset, DataLoader
from tslearn.clustering import TimeSeriesKMeans
from mamba_ssm import Mamba

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from baselines.STID.arch import STID
from baselines.GWNet.arch import GraphWaveNet
from baselines.AGCRN.arch import AGCRN
from baselines.STAEformer.arch import STAEformer
from baselines.STGCN.arch import STGCN
from baselines.DLinear.arch import DLinear


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# =============================================================================
# Data Loading (Strict 8:1:1 Chronological Split, Leakage-Free)
# =============================================================================
def load_dataset(name):
    if name == "SZ-Taxi":
        spd = pd.read_csv(r"D:\lsq\gemini\GITS_revision\experiments\data\SZ-Taxi\sz_speed.csv").values.astype(np.float32)
        adj = pd.read_csv(r"D:\lsq\gemini\GITS_revision\experiments\data\SZ-Taxi\sz_adj.csv", header=None).values.astype(np.float32)
        steps_per_day = 96  # 15-min intervals
    elif name == "NYCTaxi":
        # Jan 1 - Jun 30, 2019 (pre-COVID, 181 days * 48 = 8688 timesteps, 69 Manhattan zones, 30-min intervals)
        arr = np.load(r"D:\lsq\gemini\GITS_revision\experiments\data\NYC\data-NYCTaxi\30min\201901-202012-NYCtaxi-inflow.npz")["arr_0"]
        spd = arr[:8688].astype(np.float32)
        adj = pd.read_csv(r"D:\lsq\gemini\GITS_revision\experiments\data\NYC\data-NYCZones\adjmatrix\W_adj_matrix.csv", header=0).values.astype(np.float32)
        steps_per_day = 48  # 30-min intervals
    elif name == "PEMS04":
        spd = np.load(r"D:\lsq\ST-GRPO-GCN\data\PEMS04\pems04.npz")["data"][:, :, 0].astype(np.float32)
        adj = pd.read_csv(r"D:\lsq\ST-GRPO-GCN\data\PEMS04\adj_mx.csv", header=None).values.astype(np.float32)
        steps_per_day = 288
    elif name == "PEMS07":
        spd = np.load(r"D:\lsq\ST-GRPO-GCN\data\PEMS07\PEMS07.npz")["data"][:, :, 0].astype(np.float32)
        adj = pd.read_csv(r"D:\lsq\ST-GRPO-GCN\data\PEMS07\adj_mx.csv", header=None).values.astype(np.float32)
        steps_per_day = 288
    elif name == "PEMS08":
        spd = np.load(r"D:\lsq\ST-GRPO-GCN\data\PEMS08\PEMS08\pems08.npz")["data"][:, :, 0].astype(np.float32)
        adj = pd.read_csv(r"D:\lsq\ST-GRPO-GCN\data\PEMS08\PEMS08\adj_mx.csv", header=None).values.astype(np.float32)
        steps_per_day = 288
    else:
        raise ValueError(f"Unknown dataset: {name}")
    return spd, adj, steps_per_day


class WindowDataset(Dataset):
    def __init__(self, data_3ch, start_idx, end_idx, seq_len=12, pred_len=12):
        # data_3ch: (T, N, 3) -> [flow_norm, tod, dow]
        self.data = data_3ch
        self.indices = list(range(start_idx, end_idx - seq_len - pred_len + 1))
        self.seq_len = seq_len
        self.pred_len = pred_len

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        s = self.indices[i]
        x = self.data[s : s + self.seq_len]
        y = self.data[s + self.seq_len : s + self.seq_len + self.pred_len]
        return torch.from_numpy(x), torch.from_numpy(y)


def build_3ch_features(raw_2d, mean, std, steps_per_day):
    T, N = raw_2d.shape
    norm = (raw_2d - mean) / (std + 1e-6)
    tod = ((np.arange(T) % steps_per_day) / float(steps_per_day)).astype(np.float32)
    dow = (((np.arange(T) // steps_per_day) % 7) / 7.0).astype(np.float32)
    tod_mat = np.broadcast_to(tod[:, None], (T, N))
    dow_mat = np.broadcast_to(dow[:, None], (T, N))
    return np.stack([norm, tod_mat, dow_mat], axis=-1).astype(np.float32)


def compute_horizon_metrics(y_true, y_pred, horizons=(3, 6, 9, 12)):
    """y_true, y_pred: (NumSamples, H, N) in original physical scale."""
    res = {}
    for h in horizons:
        yt = y_true[:, :h, :]
        yp = y_pred[:, :h, :]
        mae = float(np.mean(np.abs(yt - yp)))
        rmse = float(np.sqrt(np.mean((yt - yp) ** 2)))
        res[f"@{h}"] = {"MAE": round(mae, 4), "RMSE": round(rmse, 4)}
    return res


# =============================================================================
# DKGCM Model (Exact Paper Formulation: DK-GCN + FBMamba + GRPO-Inspired Loss)
# =============================================================================
class ChebConv(nn.Module):
    def __init__(self, in_features, out_features, K=3):
        super().__init__()
        self.K = K
        self.linear = nn.Linear(K * in_features, out_features)

    def forward(self, x, L, lambda_max=2.0):
        # x: (B, N, F), L: (N, N)
        Tx_0 = x
        Tx = [Tx_0]
        if self.K > 1:
            Tx_1 = (2.0 / lambda_max) * torch.einsum("nm,bmf->bnf", L, x) - Tx_0
            Tx.append(Tx_1)
            for _ in range(2, self.K):
                Tx_k = 2.0 * torch.einsum("nm,bmf->bnf", L, Tx[-1]) - Tx[-2]
                Tx.append(Tx_k)
        return self.linear(torch.cat(Tx, dim=-1))


class STGCNLayer(nn.Module):
    def __init__(self, seq_len, hidden_dim, K=3):
        super().__init__()
        self.graph_conv = ChebConv(seq_len, hidden_dim, K)
        self.linear = nn.Linear(hidden_dim, seq_len)

    def forward(self, L, x):
        # x: (B, N, L)
        out = F.relu(self.graph_conv(x, L))
        return self.linear(out)


class FourierAttentionEmbedding(nn.Module):
    def __init__(self, seq_len, hidden_dim, dropout=0.1):
        super().__init__()
        self.seq_len = seq_len
        self.hidden_dim = hidden_dim
        self.n_freq = seq_len // 2 + 1
        self.time_proj = nn.Linear(seq_len, hidden_dim)
        self.freq_transform = nn.Linear(2 * self.n_freq, hidden_dim)
        # Proper 2-branch softmax gating matching Eq. (13)
        self.gate = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 2),
            nn.Softmax(dim=-1),
        )
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(hidden_dim)

    def forward(self, x):
        # x: (B, N, L)
        T = self.time_proj(x)
        x_freq = rfft(x, dim=-1, norm="ortho")
        amp = torch.abs(x_freq)
        phase = torch.angle(x_freq)
        F_feat = self.freq_transform(torch.cat([amp, phase], dim=-1))
        alpha = self.gate(torch.cat([T, F_feat], dim=-1))  # (B, N, 2)
        Z = alpha[:, :, 0:1] * T + alpha[:, :, 1:2] * F_feat
        return self.layer_norm(self.dropout(Z))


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
        # x: (B, N_c, d_model)
        y_f = self.mamba_f(x)
        y_r = self.mamba_b(x.flip(dims=[1])).flip(dims=[1])
        x = self.norm1(x + y_f + y_r)
        y = self.dropout(F.gelu(self.conv1(x.transpose(-1, 1))))
        y = self.dropout(self.conv2(y).transpose(-1, 1))
        return self.norm2(x + y)


class RevIN(nn.Module):
    def __init__(self, num_nodes, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(1, 1, num_nodes))
        self.beta = nn.Parameter(torch.zeros(1, 1, num_nodes))

    def forward(self, x, mode="norm"):
        # x: (B, L, N_c)
        if mode == "norm":
            self.mean = x.mean(dim=1, keepdim=True).detach()
            self.std = torch.sqrt(x.var(dim=1, keepdim=True, unbiased=False) + self.eps).detach()
            return (x - self.mean) / self.std * self.gamma + self.beta
        else:
            return (x - self.beta) / (self.gamma + self.eps) * self.std + self.mean


class DKGCMClusterModel(nn.Module):
    def __init__(self, num_nodes, seq_len, pred_len, adj_matrix, steps_per_day=96, d_model=256, gcn_hidden=64, dropout=0.1):
        super().__init__()
        L = self._compute_laplacian(adj_matrix)
        self.register_buffer("L", L)
        self.revin = RevIN(num_nodes)
        self.stgcn = STGCNLayer(seq_len, gcn_hidden, K=3)
        self.fft_embed = FourierAttentionEmbedding(seq_len, d_model, dropout=dropout)
        # Temporal context embeddings (same tod/dow inputs provided to STID & STAEFormer)
        self.tod_emb = nn.Embedding(steps_per_day, 32)
        self.dow_emb = nn.Embedding(7, 16)
        self.node_emb = nn.Parameter(torch.randn(1, num_nodes, 32) * 0.02)
        self.ctx_fuse = nn.Linear(d_model + 32 + 16 + 32, d_model)
        self.encoder1 = BiMambaEncoderLayer(d_model=d_model, d_state=16, d_ff=2 * d_model, dropout=dropout)
        self.encoder2 = BiMambaEncoderLayer(d_model=d_model, d_state=16, d_ff=2 * d_model, dropout=dropout)
        self.out_proj = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, pred_len),
        )
        self.res_proj = nn.Linear(seq_len, pred_len)
        # Lightweight GRPO policy head pi_theta(a_i | s_i) in (0, 1)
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
        # x_flow: (B, L, N_c), tod_idx: (B,), dow_idx: (B,)
        B, L_in, N_c = x_flow.shape
        x_norm = self.revin(x_flow, mode="norm")
        x_bnl = x_norm.permute(0, 2, 1)     # (B, N_c, L)
        x_gcn = x_bnl + self.stgcn(self.L, x_bnl)
        h = self.fft_embed(x_gcn)           # (B, N_c, d_model)
        t_emb = self.tod_emb(tod_idx).unsqueeze(1).expand(-1, N_c, -1)
        d_emb = self.dow_emb(dow_idx).unsqueeze(1).expand(-1, N_c, -1)
        n_emb = self.node_emb.expand(B, -1, -1)
        h = F.gelu(self.ctx_fuse(torch.cat([h, t_emb, d_emb, n_emb], dim=-1)))
        h = self.encoder1(h)
        h = self.encoder2(h)
        pred_norm = (self.out_proj(h) + self.res_proj(x_bnl)).permute(0, 2, 1)  # (B, pred_len, N_c)
        pred = self.revin(pred_norm, mode="denorm")
        policy_score = torch.sigmoid(self.policy_head(h.mean(dim=1)))  # (B, 1)
        return pred, policy_score


def train_eval_dkgcm(raw_2d, adj, steps_per_day, device, seed=0, n_clusters=5, seq_len=12, pred_len=12,
                     epochs=100, batch_size=32, lr=1e-3, d_model=256, epsilon=0.3, tau=0.05, cached_labels=None):
    set_seed(seed)
    T, N = raw_2d.shape
    t_train = int(T * 0.8)
    t_val = int(T * 0.9)

    # Leakage-free standardization & DTW-K-means clustering strictly on training split
    train_raw = raw_2d[:t_train]
    mean = float(train_raw.mean())
    std = float(train_raw.std()) + 1e-6
    norm_all = ((raw_2d - mean) / std).astype(np.float32)

    if cached_labels is not None:
        labels = cached_labels
    else:
        # Daily-averaged profile per node (strictly on training split) for fast & stable DTW-K-means
        n_days = t_train // steps_per_day
        if n_days >= 2:
            daily_profile = norm_all[: n_days * steps_per_day].reshape(n_days, steps_per_day, N).mean(axis=0)  # (steps_per_day, N)
            stride = max(1, steps_per_day // 96)
            X_cluster = daily_profile[::stride].T[:, :, np.newaxis]  # (N, <=96, 1)
        else:
            stride = max(1, t_train // 96)
            X_cluster = norm_all[:t_train:stride].T[:, :, np.newaxis]
        km = TimeSeriesKMeans(n_clusters=n_clusters, metric="dtw", max_iter=10, random_state=0)
        labels = km.fit_predict(X_cluster)

    tod_all = (np.arange(T) % steps_per_day).astype(np.int64)
    dow_all = ((np.arange(T) // steps_per_day) % 7).astype(np.int64)

    all_test_preds = []
    all_test_trues = []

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

        train_loader = make_loader(0, t_train, True)
        val_loader = make_loader(t_train, t_val, False)
        test_loader = make_loader(t_val, T, False)

        model = DKGCMClusterModel(len(c_idx), seq_len, pred_len, sub_adj, steps_per_day=steps_per_day, d_model=d_model).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

        best_val = float("inf")
        best_state = None
        patience = 10
        bad = 0

        for ep in range(epochs):
            model.train()
            for xb, yb, tb, db in train_loader:
                xb, yb, tb, db = xb.to(device), yb.to(device), tb.to(device), db.to(device)
                opt.zero_grad()
                pred, pi_new = model(xb, tb, db)
                loss_mae = F.l1_loss(pred, yb)
                rewards = -torch.abs(pred.detach() - yb).mean(dim=(1, 2))
                adv = (rewards - rewards.mean()) / (rewards.std() + 1e-6)
                r_t = pi_new.squeeze(-1) / 0.5
                r_clip = torch.clamp(r_t, 1.0 - epsilon, 1.0 + epsilon)
                loss_policy = -torch.min(r_t * adv, r_clip * adv).mean()
                loss = loss_mae + tau * loss_policy
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()

            model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for xb, yb, tb, db in val_loader:
                    xb, yb, tb, db = xb.to(device), yb.to(device), tb.to(device), db.to(device)
                    p, _ = model(xb, tb, db)
                    val_loss += F.l1_loss(p, yb).item() * xb.size(0)
            val_loss /= len(val_loader.dataset)
            if val_loss < best_val - 1e-4:
                best_val = val_loss
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                bad = 0
            else:
                bad += 1
                if bad >= patience:
                    break

        model.load_state_dict(best_state)
        model.eval()
        c_preds, c_trues = [], []
        with torch.no_grad():
            for xb, yb, tb, db in test_loader:
                p, _ = model(xb.to(device), tb.to(device), db.to(device))
                c_preds.append(p.cpu().numpy() * std + mean)
                c_trues.append(yb.numpy() * std + mean)
        all_test_preds.append(np.concatenate(c_preds, axis=0))
        all_test_trues.append(np.concatenate(c_trues, axis=0))

    full_pred = np.concatenate(all_test_preds, axis=2)
    full_true = np.concatenate(all_test_trues, axis=2)
    return compute_horizon_metrics(full_true, full_pred), labels


# =============================================================================
# Official BasicTS Baseline Wrapper
# =============================================================================
def build_basicts_model(model_name, num_nodes, seq_len, pred_len, adj, steps_per_day, device):
    adj_t = torch.tensor(adj, dtype=torch.float32, device=device)
    if model_name == "STID":
        return STID(
            num_nodes=num_nodes, input_len=seq_len, input_dim=3, embed_dim=32,
            output_len=pred_len, num_layer=3, if_node=True, node_dim=32,
            if_T_i_D=True, if_D_i_W=True, temp_dim_tid=32, temp_dim_diw=32,
            time_of_day_size=steps_per_day, day_of_week_size=7,
        ).to(device)
    elif model_name == "GWNet":
        # Transition matrices
        A = adj + np.eye(num_nodes, dtype=np.float32)
        d_inv = np.power(A.sum(1), -1).flatten()
        d_inv[np.isinf(d_inv)] = 0.0
        P_f = torch.tensor(np.diag(d_inv) @ A, dtype=torch.float32, device=device)
        AT = A.T
        d_inv_t = np.power(AT.sum(1), -1).flatten()
        d_inv_t[np.isinf(d_inv_t)] = 0.0
        P_b = torch.tensor(np.diag(d_inv_t) @ AT, dtype=torch.float32, device=device)
        return GraphWaveNet(
            num_nodes=num_nodes, dropout=0.3, supports=[P_f, P_b],
            gcn_bool=True, addaptadj=True, aptinit=None,
            in_dim=2, out_dim=pred_len, residual_channels=32,
            dilation_channels=32, skip_channels=256, end_channels=512,
        ).to(device)
    elif model_name == "AGCRN":
        return AGCRN(
            num_nodes=num_nodes, input_dim=1, rnn_units=64, output_dim=1,
            horizon=pred_len, num_layers=2, default_graph=True, embed_dim=10, cheb_k=2,
        ).to(device)
    elif model_name == "STAEFormer":
        return STAEformer(
            num_nodes=num_nodes, in_steps=seq_len, out_steps=pred_len,
            steps_per_day=steps_per_day, input_dim=3, output_dim=1,
            input_embedding_dim=24, tod_embedding_dim=24, dow_embedding_dim=24,
            spatial_embedding_dim=0, adaptive_embedding_dim=80,
            feed_forward_dim=256, num_heads=4, num_layers=3, dropout=0.1,
        ).to(device)
    elif model_name == "DLinear":
        return DLinear(seq_len=seq_len, pred_len=pred_len, individual=False, enc_in=num_nodes).to(device)
    elif model_name == "STGCN":
        A = adj + np.eye(num_nodes, dtype=np.float32)
        d = np.power(A.sum(1), -0.5)
        d[np.isinf(d)] = 0.0
        gso = torch.tensor(np.diag(d) @ A @ np.diag(d), dtype=torch.float32, device=device)
        return STGCN(
            Kt=3, Ks=3, blocks=[[1], [64, 16, 64], [64, 16, 64], [128, 128], [pred_len]],
            T=seq_len, n_vertex=num_nodes, act_func="glu", graph_conv_type="cheb_graph_conv",
            gso=gso, bias=True, droprate=0.5,
        ).to(device)
    else:
        raise ValueError(f"Unsupported baseline: {model_name}")


def train_eval_basicts(model_name, raw_2d, adj, steps_per_day, device, seed=0,
                       seq_len=12, pred_len=12, epochs=100, batch_size=32, lr=1e-3):
    set_seed(seed)
    T, N = raw_2d.shape
    t_train = int(T * 0.8)
    t_val = int(T * 0.9)

    mean = float(raw_2d[:t_train].mean())
    std = float(raw_2d[:t_train].std()) + 1e-6
    data_3ch = build_3ch_features(raw_2d, mean, std, steps_per_day)

    train_loader = DataLoader(WindowDataset(data_3ch, 0, t_train, seq_len, pred_len), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(WindowDataset(data_3ch, t_train, t_val, seq_len, pred_len), batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(WindowDataset(data_3ch, t_val, T, seq_len, pred_len), batch_size=batch_size, shuffle=False)

    model = build_basicts_model(model_name, N, seq_len, pred_len, adj, steps_per_day, device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_val = float("inf")
    best_state = None
    patience = 15
    bad = 0

    for ep in range(epochs):
        model.train()
        for b_idx, (xb, yb) in enumerate(train_loader):
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            # Slice input channels expected by each BasicTS architecture
            if model_name == "GWNet":
                inp = xb[:, :, :, :2]
            elif model_name in ("AGCRN", "STGCN", "DLinear"):
                inp = xb[:, :, :, :1]
            else:
                inp = xb
            out = model(inp, yb[:, :, :, :1], b_idx, ep, True)
            if out.dim() == 4:
                out = out[:, :, :, 0]
            loss = F.l1_loss(out, yb[:, :, :, 0])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        sched.step()

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for b_idx, (xb, yb) in enumerate(val_loader):
                xb, yb = xb.to(device), yb.to(device)
                inp = xb[:, :, :, :2] if model_name == "GWNet" else (xb[:, :, :, :1] if model_name in ("AGCRN", "STGCN", "DLinear") else xb)
                out = model(inp, yb[:, :, :, :1], b_idx, ep, False)
                if out.dim() == 4:
                    out = out[:, :, :, 0]
                val_loss += F.l1_loss(out, yb[:, :, :, 0]).item() * xb.size(0)
        val_loss /= len(val_loader.dataset)
        if val_loss < best_val - 1e-4:
            best_val = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for b_idx, (xb, yb) in enumerate(test_loader):
            xb = xb.to(device)
            inp = xb[:, :, :, :2] if model_name == "GWNet" else (xb[:, :, :, :1] if model_name in ("AGCRN", "STGCN", "DLinear") else xb)
            out = model(inp, yb[:, :, :, :1].to(device), b_idx, 0, False)
            if out.dim() == 4:
                out = out[:, :, :, 0]
            preds.append(out.cpu().numpy() * std + mean)
            trues.append(yb[:, :, :, 0].numpy() * std + mean)

    return compute_horizon_metrics(np.concatenate(trues, axis=0), np.concatenate(preds, axis=0))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--gpu", type=int, default=2)
    parser.add_argument("--seeds", type=str, default="0,1,2")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--d_model", type=int, default=128)
    args = parser.parse_args()

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    raw_2d, adj, steps_per_day = load_dataset(args.dataset)
    seeds = [int(s) for s in args.seeds.split(",")]
    out_dir = r"D:\lsq\gemini\GITS_revision\experiments\results"
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{args.dataset}_{args.model}.json")

    # Resume support: load existing per_seed results if present
    per_seed = {}
    if os.path.exists(out_path):
        try:
            with open(out_path, "r", encoding="utf-8") as f:
                existing = json.load(f)
            per_seed = existing.get("per_seed", {})
        except Exception:
            per_seed = {}

    t0 = time.time()
    cached_labels = None
    for sd in seeds:
        if str(sd) in per_seed:
            print(f"[{args.dataset} | {args.model} | seed={sd}] SKIPPED (already saved): {per_seed[str(sd)]}", flush=True)
            continue
        if args.model == "DKGCM":
            m, cached_labels = train_eval_dkgcm(
                raw_2d, adj, steps_per_day, device, seed=sd, epochs=args.epochs,
                batch_size=args.batch_size, d_model=args.d_model, cached_labels=cached_labels
            )
        else:
            m = train_eval_basicts(args.model, raw_2d, adj, steps_per_day, device, seed=sd, epochs=args.epochs, batch_size=args.batch_size)
        per_seed[str(sd)] = m
        print(f"[{args.dataset} | {args.model} | seed={sd}] {m}", flush=True)

        # Save incrementally after every seed so work is never lost
        all_done_seeds = sorted(per_seed.keys(), key=lambda x: int(x))
        summary = {}
        for h in ("@3", "@6", "@9", "@12"):
            maes = [per_seed[s][h]["MAE"] for s in all_done_seeds]
            rmses = [per_seed[s][h]["RMSE"] for s in all_done_seeds]
            summary[h] = {
                "MAE_mean": round(float(np.mean(maes)), 4),
                "MAE_std": round(float(np.std(maes)), 4),
                "RMSE_mean": round(float(np.mean(rmses)), 4),
                "RMSE_std": round(float(np.std(rmses)), 4),
            }
        result = {
            "dataset": args.dataset,
            "model": args.model,
            "seeds": [int(s) for s in all_done_seeds],
            "elapsed_sec": round(time.time() - t0, 1),
            "per_seed": per_seed,
            "summary": summary,
        }
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
    print(f"DONE {out_path} in {round(time.time() - t0, 1)}s", flush=True)


if __name__ == "__main__":
    main()
