# PINN Study Report (Draft)

## Abstract

This project applies a physics-informed neural network (PINN) to the transient two-dimensional heat equation. The network is trained from the governing equation, initial condition, and boundary conditions without labeled training data. Existing ablations show that Fourier features lowered mean relative L2 error compared with the baseline, but the result remained above the project's target. Adaptive-loss and PINN/FDM comparisons are incomplete or invalid and are reported accordingly.

## Introduction

The heat equation models diffusion of thermal energy. Conventional numerical solvers discretize space and time, whereas a PINN represents the solution continuously and uses automatic differentiation to penalize violations of the governing equation and constraints. The repository provides an exact solution for a controlled benchmark and an explicit finite-difference solver for future cross-method comparison.

## Problem setup

The modeled temperature \(T(x,y,t)\) satisfies

\[
\frac{\partial T}{\partial t}
= \alpha\left(\frac{\partial^2 T}{\partial x^2}
+ \frac{\partial^2 T}{\partial y^2}\right),
\qquad (x,y)\in[0,1]^2,\quad t\in[0,1],
\]

with \(\alpha=0.01\). The initial condition is

\[
T(x,y,0)=\sin(\pi x)\sin(\pi y),
\]

and all four edges have zero Dirichlet temperature:
\(T(0,y,t)=T(1,y,t)=T(x,0,t)=T(x,1,t)=0\).
The corresponding analytical solution is
\(\sin(\pi x)\sin(\pi y)\exp(-2\pi^2\alpha t)\).

## Method

The default model is a fully connected `tanh` network mapping \((x,y,t)\)
to temperature. Automatic differentiation computes the time derivative and
second spatial derivatives. The objective combines mean-squared PDE residual,
initial-condition, and boundary-condition losses with configured weights.

Optional random Fourier features embed the coordinates before prediction.
Optional adaptive loss balancing is exposed in configuration, but the current
training loop does not apply it; the recorded adaptive-loss result is therefore
not evidence for or against that method. Residual-based adaptive refinement
(RAR) can add high-residual collocation points when enabled. No completed RAR
metrics are available. These options do not change default training behavior.

## Experiments

The completed ablations used the cosine learning-rate scheduler, CPU
execution, and the same configured collocation sizes. Baseline and Fourier
experiments have completed runs for seeds 0 and 1; the adaptive-loss method
has a completed run for seed 0 only. The recorded ablation setup used 1,000
epochs per run. These setup details and the measured values below are from
[the ablation record](ABLATIONS.md).

Hardware model: **TBD**. The allowed experiment summary does not identify it.
No training was run while preparing this report.

## Results

Mean relative L2 error is averaged across the configured evaluation times,
then across the completed seeds. Training time is the recorded mean per run.
The source reports population standard deviation across seeds where available.

| Method | Completed seeds | Mean relative L2 (%) | Mean training time (s) |
|---|---:|---:|---:|
| Baseline | 2 (0, 1) | 7.3961 | 368.51 |
| Fourier features | 2 (0, 1) | 2.3207 | 630.50 |
| Adaptive loss | 1 (0) | 9.3168 | 258.97 |

![Measured ablation comparison](figures/ablation_bar_chart.png)

The adaptive-loss row is invalid as a test of weighting because the option is
not used by the training loop. Fourier-plus-adaptive and RAR results are
**TBD** because no completed metrics are recorded. PINN/FDM comparison
measurements are **TBD** because no comparison result is available.

## Discussion and limitations

Fourier features reduced the measured mean error relative to the baseline but
did not meet the project's 2% target. The study is limited to one smooth
initial mode and a regular unit-square domain. Incomplete ablations, the
unused adaptive-loss option, and the lack of a measured PINN/FDM comparison
prevent broader conclusions about method performance.

## Future work

- Connect and validate adaptive loss balancing before interpreting its
  experiment.
- Complete RAR and Fourier-plus-adaptive runs with recorded metrics.
- Generate and inspect PINN/FDM comparison measurements.
- Expand the benchmark to more challenging initial fields and boundary
  conditions.

## References

1. M. Raissi, P. Perdikaris, and G. E. Karniadakis, “Physics-informed neural
   networks: A deep learning framework for solving forward and inverse
   problems involving nonlinear partial differential equations,” *Journal of
   Computational Physics*, vol. 378, pp. 686–707, 2019.
   https://doi.org/10.1016/j.jcp.2018.10.045
2. M. Tancik et al., “Fourier Features Let Networks Learn High Frequency
   Functions in Low Dimensional Domains,” *Advances in Neural Information
   Processing Systems*, 2020. https://arxiv.org/abs/2006.10739
3. S. Wang, Y. Teng, and P. Perdikaris, “Understanding and mitigating gradient
   flow pathologies in physics-informed neural networks,” *SIAM Journal on
   Scientific Computing*, vol. 43, no. 5, pp. A3055–A3081, 2021.
   https://doi.org/10.1137/20M1318043
