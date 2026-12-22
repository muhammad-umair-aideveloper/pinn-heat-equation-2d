# Technical Report: `pinn-heat-equation-2d`

## 1. Hardware & Environment
- **CPU**: Intel(R) Core(TM) i5-6300U CPU @ 2.40GHz (2 cores, 4 logical processors), CPU only (no GPU)
- **Framework**: PyTorch 2.15.0+cpu, Python 3.14.3

## 2. Results

### 2.1 Baseline (Full Budget: 5,000 Epochs, 1 Seed `seed=42`)
- **Mean Relative $L_2$ Error**: **0.8612%** (5,000 epochs, `seed=42`)
  - `t=0.00`: `0.7690%` (5,000 epochs, `seed=42`)
  - `t=0.25`: `0.8321%` (5,000 epochs, `seed=42`)
  - `t=0.50`: `0.8789%` (5,000 epochs, `seed=42`)
  - `t=1.00`: `0.9648%` (5,000 epochs, `seed=42`)
- **Wall-Clock Time**: **1215.65 s** (5,000 epochs, `seed=42`)

### 2.2 Controlled Ablations (Short-Budget: 1,000 Epochs, `docs/ablation_summary.csv`)
> [!NOTE]
> These are **short-budget (1,000-epoch)** runs intended for relative comparison among methods only. They must **not** be compared directly against the 5,000-epoch baseline above.

| Method | Budget (Epochs) | Seeds | Rel $L_2$ Error (%) | Max Abs Error | Train Time (s) | Parameters |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| `baseline` | 1,000 (short-budget) | 2 | 7.3961 ± 1.9208 | 0.1254 ± 0.0199 | 368.51 ± 18.65 | 12,801 |
| `fourier` | 1,000 (short-budget) | 2 | 2.3207 ± 0.6151 | 0.0536 ± 0.0103 | 630.50 ± 19.50 | 20,801 |
| `adaptive` | 1,000 (short-budget) | 1 | 9.3168 ± 0.0000 | 0.1453 ± 0.0000 | 258.97 ± 0.00 | 12,801 |
| `fourier_adaptive` | 1,000 (short-budget) | — | TBD | TBD | TBD | — |

### 2.3 Pending Result Sets
- **Hyperparameter Sweep**: `TBD` (see `docs/HYPERPARAMETERS.md`)
- **Inverse Problem & Day 9 Variants**: `TBD`

## 3. Discussion & Limitations
- Within the **short-budget (1,000-epoch)** comparison, `fourier` (2 seeds) reduced mean relative $L_2$ error from `7.3961%` to `2.3207%`, at ~1.7x higher CPU runtime (`630.50 s` vs `368.51 s`).
- Within the **short-budget (1,000-epoch)** comparison, `adaptive` (1 seed) did not improve over `baseline` (`9.3168%` vs `7.3961%`).
- **Not yet tested**: `fourier_adaptive`, full 5,000-epoch OAT hyperparameter sweep, inverse problem noise sensitivity, and Day 9 problem variants.
