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
- **Training Time**: 349.85 s

## Relative $L_2$ Error vs Exact Solution

Exact solution: $T(x, y, t) = \sin(\pi x) \sin(\pi y) \exp(-2 \pi^2 \alpha t)$

| Time ($t$) | Relative $L_2$ Error (%) | Max Absolute Error | Mean Absolute Error | Status |
|:---:|:---:|:---:|:---:|:---:|
| 0.00 | 5.0034% | 0.095851 | 0.020673 | ABOVE TARGET |
| 0.25 | 5.4493% | 0.105584 | 0.020067 | ABOVE TARGET |
| 0.50 | 5.8907% | 0.105190 | 0.020353 | ABOVE TARGET |
| 1.00 | 5.5578% | 0.080847 | 0.018253 | ABOVE TARGET |

**Mean Relative $L_2$ Error across all snapshots**: **5.4753%**

> [!WARNING]
> Some evaluation snapshots exceed 2.0%. Fine-tuning or extended training recommended.
