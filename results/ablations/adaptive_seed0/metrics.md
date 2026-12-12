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
- **Training Time**: 258.97 s

## Relative $L_2$ Error vs Exact Solution

Exact solution: $T(x, y, t) = \sin(\pi x) \sin(\pi y) \exp(-2 \pi^2 \alpha t)$

| Time ($t$) | Relative $L_2$ Error (%) | Max Absolute Error | Mean Absolute Error | Status |
|:---:|:---:|:---:|:---:|:---:|
| 0.00 | 7.2255% | 0.141923 | 0.029403 | ABOVE TARGET |
| 0.25 | 8.5808% | 0.145292 | 0.032002 | ABOVE TARGET |
| 0.50 | 9.8759% | 0.135669 | 0.035102 | ABOVE TARGET |
| 1.00 | 11.5851% | 0.107999 | 0.038407 | ABOVE TARGET |

**Mean Relative $L_2$ Error across all snapshots**: **9.3168%**

> [!WARNING]
> Some evaluation snapshots exceed 2.0%. Fine-tuning or extended training recommended.
