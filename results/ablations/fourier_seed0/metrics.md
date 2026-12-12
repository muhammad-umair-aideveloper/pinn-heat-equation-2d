# PINN Heat Equation 2D - Evaluation Metrics

## Experimental Setup
- **Hardware (CPU)**: Intel64 Family 6 Model 78 Stepping 3, GenuineIntel
- **Operating System**: Windows 10
- **Python Version**: 3.14.3
- **PyTorch Version**: 2.15.0+cpu
- **Spatial Resolution**: 50 x 50 uniform grid
- **Thermal Diffusivity (alpha)**: 0.01
- **Training Epochs**: 1000
- **Collocation Points**: 5000 interior, 1000 IC, 1000 BC
- **Training Time**: 611.00 s

## Relative $L_2$ Error vs Exact Solution

Exact solution: $T(x, y, t) = \sin(\pi x) \sin(\pi y) \exp(-2 \pi^2 \alpha t)$

| Time ($t$) | Relative $L_2$ Error (%) | Max Absolute Error | Mean Absolute Error | Status |
|:---:|:---:|:---:|:---:|:---:|
| 0.00 | 0.9471% | 0.021507 | 0.003585 | PASSED (< 2%) |
| 0.25 | 1.4525% | 0.023616 | 0.005450 | PASSED (< 2%) |
| 0.50 | 1.8381% | 0.027637 | 0.006688 | PASSED (< 2%) |
| 1.00 | 2.5846% | 0.063945 | 0.008189 | ABOVE TARGET |

**Mean Relative $L_2$ Error across all snapshots**: **1.7056%**

> [!WARNING]
> Some evaluation snapshots exceed 2.0%. Fine-tuning or extended training recommended.
