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
- **Training Time**: 649.99 s

## Relative $L_2$ Error vs Exact Solution

Exact solution: $T(x, y, t) = \sin(\pi x) \sin(\pi y) \exp(-2 \pi^2 \alpha t)$

| Time ($t$) | Relative $L_2$ Error (%) | Max Absolute Error | Mean Absolute Error | Status |
|:---:|:---:|:---:|:---:|:---:|
| 0.00 | 1.2063% | 0.030804 | 0.004528 | PASSED (< 2%) |
| 0.25 | 2.2183% | 0.028669 | 0.008766 | ABOVE TARGET |
| 0.50 | 3.5276% | 0.040540 | 0.013231 | ABOVE TARGET |
| 1.00 | 4.7908% | 0.043287 | 0.016514 | ABOVE TARGET |

**Mean Relative $L_2$ Error across all snapshots**: **2.9358%**

> [!WARNING]
> Some evaluation snapshots exceed 2.0%. Fine-tuning or extended training recommended.
