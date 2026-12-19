# Hyperparameter Sensitivity Study (Day 10)

One-at-a-time (OAT) sweep around `configs/default.yaml` (`width=64`, `depth=4`, `n_collocation_pde=5000`, `lr=0.001`, `activation=tanh`).

## Sweep Parameters
- **width** (`hidden_dim`): `[32, 64, 128]`
- **depth** (`num_hidden_layers`): `[3, 4, 5]`
- **collocation** (`n_collocation_pde`): `[2500, 5000, 10000]`
- **lr** (`learning_rate`): `[0.0003, 0.001, 0.003]`
- **activation** (`activation`): `[tanh, silu, sin]`

## Results Table
| Setting | Rel $L_2$ Error (%) | Max Abs Error | Train Time (s) | Parameters |
|---|---|---|---|---|
| `default` | TBD | TBD | TBD | TBD |
| `width_32` | TBD | TBD | TBD | TBD |
| `width_128` | TBD | TBD | TBD | TBD |
| `depth_3` | TBD | TBD | TBD | TBD |
| `depth_5` | TBD | TBD | TBD | TBD |
| `collocation_2500` | TBD | TBD | TBD | TBD |
| `collocation_10000` | TBD | TBD | TBD | TBD |
| `lr_0.0003` | TBD | TBD | TBD | TBD |
| `lr_0.003` | TBD | TBD | TBD | TBD |
| `activation_silu` | TBD | TBD | TBD | TBD |
| `activation_sin` | TBD | TBD | TBD | TBD |

## Figures
- `docs/figures/sweep_panels.png` (TBD)
- `docs/figures/sweep_error_vs_time.png` (TBD)

## How to Run
```powershell
.venv\Scripts\python.exe scripts/run_sweep.py --only width --seeds 0 1 --epochs 5000
.venv\Scripts\python.exe scripts/aggregate_sweep.py
.venv\Scripts\python.exe scripts/plot_sweep.py
```
