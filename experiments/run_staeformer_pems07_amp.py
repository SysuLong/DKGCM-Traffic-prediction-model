import json
import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

EXP_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(EXP_DIR)
sys.path.insert(0, EXP_DIR)
sys.path.insert(0, REPO_ROOT)
from run_benchmark import set_seed, load_dataset, build_3ch_features, WindowDataset, compute_horizon_metrics
from baselines.STAEformer.arch import STAEformer


def main():
    set_seed(0)
    raw_2d, adj, steps_per_day = load_dataset("PEMS07")
    T, N = raw_2d.shape
    t_train = int(T * 0.8)
    t_val = int(T * 0.9)

    mean = float(raw_2d[:t_train].mean())
    std = float(raw_2d[:t_train].std()) + 1e-6
    data_3ch = build_3ch_features(raw_2d, mean, std, steps_per_day)

    seq_len, pred_len, batch_size, epochs = 12, 12, 8, 25
    tr_l = DataLoader(WindowDataset(data_3ch, 0, t_train, seq_len, pred_len), batch_size=batch_size, shuffle=True)
    va_l = DataLoader(WindowDataset(data_3ch, t_train, t_val, seq_len, pred_len), batch_size=batch_size, shuffle=False)
    te_l = DataLoader(WindowDataset(data_3ch, t_val, T, seq_len, pred_len), batch_size=batch_size, shuffle=False)

    device = torch.device("cuda:6")
    base_model = STAEformer(
        num_nodes=N, in_steps=seq_len, out_steps=pred_len, steps_per_day=steps_per_day,
        input_dim=3, output_dim=1, input_embedding_dim=24, tod_embedding_dim=24,
        dow_embedding_dim=24, spatial_embedding_dim=0, adaptive_embedding_dim=80,
        feed_forward_dim=256, num_heads=4, num_layers=3, dropout=0.1,
    ).to(device)
    model = nn.DataParallel(base_model, device_ids=[6, 7])

    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_val, best_state, bad = float("inf"), None, 0
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        for b_idx, (xb, yb) in enumerate(tr_l):
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            with torch.cuda.amp.autocast(dtype=torch.bfloat16):
                out = model(xb, yb[:, :, :, :1], b_idx, ep, True)
                if out.dim() == 4:
                    out = out[:, :, :, 0]
                loss = F.l1_loss(out, yb[:, :, :, 0])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        sched.step()

        model.eval()
        vl = 0.0
        with torch.no_grad():
            for b_idx, (xb, yb) in enumerate(va_l):
                xb, yb = xb.to(device), yb.to(device)
                with torch.cuda.amp.autocast(dtype=torch.bfloat16):
                    out = model(xb, yb[:, :, :, :1], b_idx, ep, False)
                    if out.dim() == 4:
                        out = out[:, :, :, 0]
                    vl += F.l1_loss(out, yb[:, :, :, 0]).item() * xb.size(0)
        vl /= len(va_l.dataset)
        print(f"[PEMS07 | STAEFormer | ep={ep+1}/{epochs}] val_l1={vl:.4f} elapsed={time.time()-t0:.1f}s", flush=True)
        if vl < best_val - 1e-4:
            best_val = vl
            best_state = {k: v.cpu().clone() for k, v in model.module.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= 6:
                break

    model.module.load_state_dict(best_state)
    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for b_idx, (xb, yb) in enumerate(te_l):
            xb = xb.to(device)
            with torch.cuda.amp.autocast(dtype=torch.bfloat16):
                out = model(xb, yb[:, :, :, :1].to(device), b_idx, 0, False)
                if out.dim() == 4:
                    out = out[:, :, :, 0]
            preds.append(out.float().cpu().numpy() * std + mean)
            trues.append(yb[:, :, :, 0].numpy() * std + mean)

    m = compute_horizon_metrics(np.concatenate(trues, axis=0), np.concatenate(preds, axis=0))
    summary = {h: {"MAE_mean": m[h]["MAE"], "MAE_std": 0.0, "RMSE_mean": m[h]["RMSE"], "RMSE_std": 0.0} for h in m}
    out_path = r"D:\lsq\gemini\GITS_revision\experiments\results\PEMS07_STAEFormer.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"dataset": "PEMS07", "model": "STAEFormer", "seeds": [0], "elapsed_sec": round(time.time() - t0, 1),
                   "per_seed": {"0": m}, "summary": summary}, f, indent=2)
    print(f"DONE {out_path} -> {m}", flush=True)


if __name__ == "__main__":
    main()
