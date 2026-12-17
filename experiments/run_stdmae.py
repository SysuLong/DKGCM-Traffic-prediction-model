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
from torch.utils.data import Dataset, DataLoader

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from baselines.STDMAE.arch import STDMAE
from baselines.STDMAE.arch.mask import Mask
from baselines.STDMAE.arch.graphwavenet import GraphWaveNet


def set_seed(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_dataset(name):
    if name == "SZ-Taxi":
        spd = pd.read_csv(r"D:\lsq\gemini\GITS_revision\experiments\data\SZ-Taxi\sz_speed.csv").values.astype(np.float32)
        adj = pd.read_csv(r"D:\lsq\gemini\GITS_revision\experiments\data\SZ-Taxi\sz_adj.csv", header=None).values.astype(np.float32)
        steps_per_day = 96
    elif name == "NYCTaxi":
        arr = np.load(r"D:\lsq\gemini\GITS_revision\experiments\data\NYC\data-NYCTaxi\30min\201901-202012-NYCtaxi-inflow.npz")["arr_0"]
        spd = arr[:8688].astype(np.float32)
        adj = pd.read_csv(r"D:\lsq\gemini\GITS_revision\experiments\data\NYC\data-NYCZones\adjmatrix\W_adj_matrix.csv", header=0).values.astype(np.float32)
        steps_per_day = 48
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
        raise ValueError(name)
    return spd, adj, steps_per_day


def build_3ch(raw_2d, mean, std, steps_per_day):
    T, N = raw_2d.shape
    norm = (raw_2d - mean) / (std + 1e-6)
    tod = ((np.arange(T) % steps_per_day) / float(steps_per_day)).astype(np.float32)
    dow = (((np.arange(T) // steps_per_day) % 7) / 7.0).astype(np.float32)
    return np.stack([norm, np.broadcast_to(tod[:, None], (T, N)), np.broadcast_to(dow[:, None], (T, N))], axis=-1).astype(np.float32)


class LongShortDataset(Dataset):
    def __init__(self, data_3ch, start_idx, end_idx, long_len, pred_len=12):
        self.data = data_3ch
        self.long_len = long_len
        self.pred_len = pred_len
        # Ensure we always have long_len history before start of forecast
        actual_start = max(start_idx, long_len)
        self.indices = list(range(actual_start, end_idx - pred_len + 1))

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        t = self.indices[i]
        x = self.data[t - self.long_len : t]  # (long_len, N, 3)
        y = self.data[t : t + self.pred_len]  # (pred_len, N, 3)
        return torch.from_numpy(x), torch.from_numpy(y)


def compute_horizon_metrics(y_true, y_pred, horizons=(3, 6, 9, 12)):
    res = {}
    for h in horizons:
        yt, yp = y_true[:, :h, :], y_pred[:, :h, :]
        res[f"@{h}"] = {
            "MAE": round(float(np.mean(np.abs(yt - yp))), 4),
            "RMSE": round(float(np.sqrt(np.mean((yt - yp) ** 2))), 4),
        }
    return res


def double_transition(adj, device):
    A = adj + np.eye(adj.shape[0], dtype=np.float32)
    d1 = np.power(A.sum(1), -1).flatten()
    d1[np.isinf(d1)] = 0.0
    P_f = torch.tensor(np.diag(d1) @ A, dtype=torch.float32, device=device)
    AT = A.T
    d2 = np.power(AT.sum(1), -1).flatten()
    d2[np.isinf(d2)] = 0.0
    P_b = torch.tensor(np.diag(d2) @ AT, dtype=torch.float32, device=device)
    return [P_f, P_b]


def pretrain_mask_on_train(train_loader, mask_args, spatial, device, epochs=15):
    args_pre = dict(mask_args)
    args_pre["mode"] = "pre-train"
    args_pre["spatial"] = spatial
    model = Mask(**args_pre).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for ep in range(epochs):
        model.train()
        for xb, _ in train_loader:
            x = xb[:, :, :, :1].to(device)
            opt.zero_grad()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                rec, lbl = model(x)
                loss = F.l1_loss(rec, lbl)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
    return model.state_dict()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    p.add_argument("--gpu", type=int, default=2)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch_size", type=int, default=32)
    args = p.parse_args()

    set_seed(0)
    device = torch.device(f"cuda:{args.gpu}")
    raw_2d, adj, steps_per_day = load_dataset(args.dataset)
    T, N = raw_2d.shape
    t_train, t_val = int(T * 0.8), int(T * 0.9)
    mean = float(raw_2d[:t_train].mean())
    std = float(raw_2d[:t_train].std()) + 1e-6
    data_3ch = build_3ch(raw_2d, mean, std, steps_per_day)

    mask_dir = os.path.join(BASICTS_DIR, "baselines", "STDMAE", "mask_save")
    pretrain_map = {
        "PEMS04": (864, os.path.join(mask_dir, "TMAE_PEMS04_864.pt"), os.path.join(mask_dir, "SMAE_PEMS04_864.pt")),
        "PEMS07": (864, os.path.join(mask_dir, "TMAE_PEMS07_864.pt"), os.path.join(mask_dir, "SMAE_PEMS07_864.pt")),
        "PEMS08": (2016, os.path.join(mask_dir, "TMAE_PEMS08_2016.pt"), os.path.join(mask_dir, "SMAE_PEMS08_2016.pt")),
    }

    t0 = time.time()
    mask_args = {
        "patch_size": 12, "in_channel": 1, "embed_dim": 96, "num_heads": 4,
        "mlp_ratio": 4, "dropout": 0.1, "mask_ratio": 0.25,
        "encoder_depth": 4, "decoder_depth": 1, "mode": "forecasting",
    }

    if args.dataset in pretrain_map:
        long_len, tmae_path, smae_path = pretrain_map[args.dataset]
    else:
        long_len = 288
        cache_dir = r"D:\lsq\gemini\GITS_revision\experiments\stdmae_ckpt"
        os.makedirs(cache_dir, exist_ok=True)
        tmae_path = os.path.join(cache_dir, f"TMAE_{args.dataset}.pt")
        smae_path = os.path.join(cache_dir, f"SMAE_{args.dataset}.pt")
        pre_tr = DataLoader(LongShortDataset(data_3ch, 0, t_train, long_len, 12), batch_size=args.batch_size, shuffle=True)
        if not os.path.exists(tmae_path):
            print(f"[{args.dataset}] Pretraining TMAE...", flush=True)
            sd_t = pretrain_mask_on_train(pre_tr, mask_args, spatial=False, device=device, epochs=15)
            torch.save({"model_state_dict": sd_t}, tmae_path)
        if not os.path.exists(smae_path):
            print(f"[{args.dataset}] Pretraining SMAE...", flush=True)
            sd_s = pretrain_mask_on_train(pre_tr, mask_args, spatial=True, device=device, epochs=15)
            torch.save({"model_state_dict": sd_s}, smae_path)

    tr_l = DataLoader(LongShortDataset(data_3ch, 0, t_train, long_len, 12), batch_size=args.batch_size, shuffle=True)
    va_l = DataLoader(LongShortDataset(data_3ch, t_train, t_val, long_len, 12), batch_size=args.batch_size, shuffle=False)
    te_l = DataLoader(LongShortDataset(data_3ch, t_val, T, long_len, 12), batch_size=args.batch_size, shuffle=False)

    supports = double_transition(adj, device)
    backend_args = {
        "num_nodes": N, "supports": supports, "dropout": 0.3, "gcn_bool": True,
        "addaptadj": True, "aptinit": None, "in_dim": 2, "out_dim": 12,
        "residual_channels": 32, "dilation_channels": 32, "skip_channels": 256,
        "end_channels": 512, "kernel_size": 2, "blocks": 4, "layers": 2,
    }

    # Build STDMAE (handle spatial flag for SMAE/TMAE)
    model = STDMAE(
        dataset_name=args.dataset, pre_trained_tmae_path=tmae_path,
        pre_trained_smae_path=smae_path, mask_args=mask_args,
        backend_args=backend_args, short_term_len=12,
    ).to(device)

    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(trainable, lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    best_val, best_state, bad = float("inf"), None, 0
    for ep in range(args.epochs):
        model.train()
        model.tmae.eval()
        model.smae.eval()
        for b_idx, (xb, yb) in enumerate(tr_l):
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(xb[:, :, :, :2], yb[:, :, :, :1], b_idx, ep)
                if out.dim() == 4:
                    out = out[:, :, :, 0]
                loss = F.l1_loss(out, yb[:, :, :, 0])
            loss.backward()
            nn.utils.clip_grad_norm_(trainable, 5.0)
            opt.step()
        sched.step()

        model.eval()
        vl = 0.0
        with torch.no_grad():
            for b_idx, (xb, yb) in enumerate(va_l):
                xb, yb = xb.to(device), yb.to(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = model(xb[:, :, :, :2], yb[:, :, :, :1], b_idx, ep)
                    if out.dim() == 4:
                        out = out[:, :, :, 0]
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
        for b_idx, (xb, yb) in enumerate(te_l):
            xb = xb.to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(xb[:, :, :, :2], yb[:, :, :, :1].to(device), b_idx, 0)
                if out.dim() == 4:
                    out = out[:, :, :, 0]
            preds.append(out.float().cpu().numpy() * std + mean)
            trues.append(yb[:, :, :, 0].numpy() * std + mean)

    m = compute_horizon_metrics(np.concatenate(trues, axis=0), np.concatenate(preds, axis=0))
    summary = {h: {"MAE_mean": m[h]["MAE"], "MAE_std": 0.0, "RMSE_mean": m[h]["RMSE"], "RMSE_std": 0.0} for h in m}
    out_path = rf"D:\lsq\gemini\GITS_revision\experiments\results\{args.dataset}_STD-MAE.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"dataset": args.dataset, "model": "STD-MAE", "seeds": [0], "elapsed_sec": round(time.time() - t0, 1),
                   "per_seed": {"0": m}, "summary": summary}, f, indent=2)
    print(f"DONE {out_path} in {round(time.time()-t0, 1)}s -> {m}", flush=True)


if __name__ == "__main__":
    main()
