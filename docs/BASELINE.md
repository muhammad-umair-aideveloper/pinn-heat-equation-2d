# Baseline Reference: `pinn-heat-equation-2d`

Recorded from the default 5,000-epoch CPU run (`configs/default.yaml`, `seed=42`).

## Configuration
- **Architecture**: 4 hidden layers x 64 units (`tanh`), Xavier uniform init
- **Collocation Points**: `n_collocation_pde=5000`, `n_collocation_ic=1000`, `n_collocation_bc=1000`
- **Loss Weights**: `weight_pde=1.0`, `weight_ic=20.0`, `weight_bc=20.0`
- **Optimizer**: Adam (`lr=0.001`), CosineAnnealingLR (`eta_min=1e-5`), `epochs=5000`
- **Hardware**: Intel(R) Core(TM) i5-6300U CPU @ 2.40GHz, CPU only
- **Wall-Clock Runtime**: 1215.65 s

## Evaluation Metrics (50 x 50 Grid)
| Time ($t$) | Relative $L_2$ Error (%) | Max Absolute Error | Mean Absolute Error |
|:---:|:---:|:---:|:---:|
| 0.00 | 0.7690% | 0.020364 | 0.003047 |
| 0.25 | 0.8321% | 0.019171 | 0.003066 |
| 0.50 | 0.8789% | 0.017928 | 0.002975 |
| 1.00 | 0.9648% | 0.016553 | 0.002948 |

- **Mean Relative $L_2$ Error**: **0.8612%**
