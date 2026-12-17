# DKGCM: A Spatio-Temporal Prediction Model for Traffic Flow by Fusing Spatial Node Clustering Method and Fourier Bidirectional Mamba Mechanism

Official PyTorch implementation for the paper **"DKGCM: A Spatio-Temporal Prediction Model for Traffic Flow by Fusing Spatial Node Clustering Method and Fourier Bidirectional Mamba Mechanism"** (*Journal of Intelligent Transportation Systems: Technology, Planning, and Operations*).

---

## Architecture Overview

DKGCM integrates three core components:
1. **DK-GCN (Temporal Similarity-Based Clustering Graph Convolution):** Applies offline Time-Series K-means with Dynamic Time Warping (DTW) and DTW Barycenter Averaging (DBA) **exclusively on the training split** to partition road sensors into $C$ temporally homogeneous sub-regions, constructs each cluster's induced road-network subgraph $A_c = A[V_c, V_c]$, and applies 3rd-order Chebyshev graph convolution (`ChebConv`, $K_{\text{cheb}} = 3$).
2. **FBMamba (Fourier Bidirectional Mamba with RMSNorm & Spatio-Temporal FiLM):** Adopts an inverted variate-token representation that fuses linear time-domain projections with real-valued orthonormal FFT amplitude–phase embeddings via two-branch Softmax gating, followed by linear-complexity $O(N_c)$ bidirectional Mamba scanning across cluster nodes modulated by **RMSNorm** and zero-initialized **Spatio-Temporal Feature-wise Linear Modulation (FiLM)** conditioned on time-of-day, day-of-week, and node identity.
3. **GRPO-Inspired Policy-Regularized Training Objective:** Combines primary L1 (MAE) regression with a critic-free group-relative advantage surrogate clipped within $[1-\epsilon, 1+\epsilon]$ ($\epsilon = 0.3$) to stabilize late-stage convergence. Optional orthogonalized **Muon** optimization is also supported.

---

## Repository Structure

```text
DKGCM-Traffic-prediction-model/
├── DKGCM.py                          # Main leakage-free DKGCM model (RMSNorm + FiLM + GRPO + optional Muon)
├── Mambalayer/                       # Pure-PyTorch fallback Mamba implementation
├── baselines/                        # All 12 standalone baseline model architectures
│   ├── AGCRN/arch/                   # AGCRN
│   ├── DCRNN/arch/                   # DCRNN
│   ├── DLinear/arch/                 # DLinear
│   ├── GWNet/arch/                   # Graph WaveNet (GWNet)
│   ├── Informer/arch/                # Informer
│   ├── MGCN/arch/                    # MGCN (Chebyshev GCN + BiMamba)
│   ├── MTGNN/arch/                   # MTGNN
│   ├── STAEformer/arch/              # STAEFormer
│   ├── STDMAE/arch/                  # STD-MAE (TMAE + SMAE + GraphWaveNet backend)
│   ├── STGCN/arch/                   # STGCN
│   ├── STID/arch/                    # STID
│   └── iTransformer/arch/            # iTransformer
├── experiments/
│   ├── run_benchmark.py              # Unified 8:1:1 chronological benchmark (BasicTS baselines + DKGCM)
│   ├── run_extra_baselines.py        # Informer, iTransformer, DCRNN, AGCRN, MTGNN, MGCN runners
│   ├── run_stdmae.py                 # Two-stage STD-MAE (TMAE/SMAE pretrain + downstream) runner
│   └── run_staeformer_pems07_amp.py  # Dual-GPU bfloat16 AMP runner for STAEFormer on 883-node PEMS07
├── requirements.txt
└── README.md
```

---

## Installation

```bash
conda create -n dkgcm python=3.10 -y
conda activate dkgcm
pip install -r requirements.txt
```

---

## Datasets

All five benchmark datasets use a **strict 8:1:1 chronological split** (train / validation / test) with **training-split-only** standardization and offline DTW-K-means clustering to guarantee zero data leakage:

| Dataset | Domain | Nodes | Timesteps | Granularity | Time Range |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **PEMS04** | Highway | 307 | 16,992 | 5 min | 01/01/2018 – 02/28/2018 |
| **PEMS07** | Highway | 883 | 28,224 | 5 min | 05/01/2017 – 08/31/2017 |
| **PEMS08** | Highway | 170 | 17,856 | 5 min | 07/01/2017 – 08/31/2017 |
| **NYCTaxi** | Urban Demand | 69 | 8,688 | 30 min | 01/01/2019 – 06/30/2019 |
| **SZ-Taxi** | Urban Road | 156 | 2,976 | 15 min | 01/01/2015 – 01/31/2015 |

---

## Quick Start & Reproducing Experiments

### 1. Run DKGCM (3 seeds, `@3 / @6 / @9 / @12` horizons)

```bash
# Highway benchmarks (PEMS04, PEMS07, PEMS08)
python DKGCM.py --dataset PEMS08 --variant film_rmsnorm --gpu 0 --seeds 0,1,2 --epochs 60 --batch_size 64 --d_model 192
python DKGCM.py --dataset PEMS04 --variant film_rmsnorm --gpu 0 --seeds 0,1,2 --epochs 60 --batch_size 64 --d_model 192
python DKGCM.py --dataset PEMS07 --variant film_rmsnorm --gpu 0 --seeds 0,1,2 --epochs 50 --batch_size 64 --d_model 192

# Optional Muon optimizer variant
python DKGCM.py --dataset PEMS08 --variant film_rmsnorm_muon --gpu 0 --seeds 0 --epochs 60 --batch_size 64 --d_model 192

# Urban traffic benchmarks (NYCTaxi & SZ-Taxi)
python DKGCM.py --dataset NYCTaxi --variant film_rmsnorm --gpu 0 --seeds 0,1,2 --epochs 60 --batch_size 64 --d_model 192
python DKGCM.py --dataset SZ-Taxi --variant film_rmsnorm --gpu 0 --seeds 0,1,2 --epochs 80 --batch_size 32 --d_model 128
```

### 2. Run Baselines (Unified Leakage-Free BasicTS Protocol)

```bash
# Official BasicTS architectures (DLinear, STGCN, GWNet, STID, STAEFormer)
python experiments/run_benchmark.py --dataset NYCTaxi --model STID --gpu 0 --seeds 0 --epochs 50 --batch_size 64

# Additional baselines (Informer, iTransformer, DCRNN, AGCRN, MTGNN, MGCN)
python experiments/run_extra_baselines.py --dataset PEMS08 --model MTGNN --gpu 0 --epochs 35 --batch_size 64

# Two-stage STD-MAE baseline (TMAE/SMAE long-history pretraining + downstream predictor)
python experiments/run_stdmae.py --dataset NYCTaxi --gpu 0 --epochs 40 --batch_size 32
```

---

## Main Results Summary

### Highway Benchmarks (Table 3: MAE across `@3 / @6 / @9 / @12`, 3 seeds `mean ± std` for DKGCM)

| Model | PEMS04 (`@3 / @6 / @9 / @12`) | PEMS07 (`@3 / @6 / @9 / @12`) | PEMS08 (`@3 / @6 / @9 / @12`) |
| :--- | :---: | :---: | :---: |
| STID | 17.52 / 18.09 / 18.48 / 18.85 | 18.14 / 18.97 / 19.56 / 20.09 | 12.84 / 13.26 / 13.59 / 13.90 |
| STAEFormer | 17.41 / 17.91 / 18.27 / 18.60 | 18.36 / 19.27 / 19.94 / 20.54 | 12.63 / 13.05 / 13.41 / 13.78 |
| STD-MAE* (864/2016-step) | 17.06 / 17.63 / 18.08 / 18.48 | 17.60 / 18.37 / 18.98 / 19.51 | 12.36 / 12.75 / 13.05 / 13.30 |
| **DKGCM (Ours, 12-step)** | **17.13±0.02 / 17.68±0.03 / 18.09±0.03 / 18.44±0.03** | **17.30±0.01 / 18.19±0.01 / 18.85±0.02 / 19.38±0.02** | **12.15±0.03 / 12.65±0.03 / 13.04±0.03 / 13.36±0.03** |

*Note: STD-MAE requires two-stage self-supervised TMAE/SMAE pretraining on 864-step (PEMS04/07) or 2,016-step (PEMS08) long-history windows, whereas DKGCM is a single-stage 12-step model. With optional Muon optimization on PEMS08, DKGCM further reaches `12.07 / 12.57 / 12.94 / 13.26` MAE.*

### Urban Traffic Benchmarks (Table 3b: `MAE / RMSE`)

| Dataset | Model | `@3` | `@6` | `@9` | `@12` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **NYCTaxi** | STID | 7.91 / 13.59 | 8.30 / 14.42 | 8.54 / 14.89 | 8.73 / 15.26 |
| **NYCTaxi** | STAEFormer | 7.74 / 13.46 | 8.19 / 14.41 | 8.48 / 14.98 | 8.68 / 15.35 |
| **NYCTaxi** | STD-MAE* | 7.73 / 13.36 | 8.18 / 14.31 | 8.48 / 14.95 | 8.72 / 15.45 |
| **NYCTaxi** | **DKGCM (Ours)** | **7.73±0.02 / 13.12±0.02** | **8.17±0.04 / 14.10±0.06** | **8.43±0.04 / 14.70±0.06** | **8.63±0.04 / 15.11±0.07** |
| **SZ-Taxi** | STD-MAE* | 2.653 / 4.241 | 2.676 / 4.272 | 2.691 / 4.291 | 2.701 / 4.303 |
| **SZ-Taxi** | GWNet | 2.639 / 4.224 | 2.661 / 4.250 | 2.673 / 4.262 | 2.681 / 4.271 |
| **SZ-Taxi** | **DKGCM (Ours)** | **2.633±0.001 / 4.218±0.002** | **2.643±0.003 / 4.231±0.004** | **2.646±0.005 / 4.232±0.007** | **2.652±0.007 / 4.237±0.008** |

---

## Citation

If you find this repository helpful, please cite our paper:

```bibtex
@article{long2026dkgcm,
  title={DKGCM: A Spatio-Temporal Prediction Model for Traffic Flow by Fusing Spatial Node Clustering Method and Fourier Bidirectional Mamba Mechanism},
  author={Long, Siqing and Huang, Xiangzhi and Xie, Jiemin and Cai, Ming and Wang, Zirun and Hao, Mai},
  journal={Journal of Intelligent Transportation Systems: Technology, Planning, and Operations},
  year={2026}
}
```
