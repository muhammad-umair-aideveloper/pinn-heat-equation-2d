# Ablation Results

## Setup

Completed runs used the 2D heat-equation PINN with 1,000 training epochs,
the cosine learning-rate scheduler, and CPU execution. Each run used 5,000
PDE, 1,000 initial-condition, and 1,000 boundary-condition points per epoch.
Evaluation used the configured 50 x 50 grid at times 0, 0.25, 0.5, and 1.0.
The run configs record the exact seed and settings for each result.

The completed baseline and Fourier runs used seeds 0 and 1. Only seed 0 has
completed metrics for the adaptive-loss configuration. The `adaptive_seed1`
directory has no final `metrics.json`; no completed `fourier_adaptive` or RAR
runs were found. Those methods are therefore omitted rather than estimated.

## Results

The relative L2 mean is the per-run mean across the four evaluation times,
then averaged across completed seeds. Standard deviations are population
standard deviations across seeds. A standard deviation is not reported for
the single adaptive-loss run.

| Method | Completed seeds | Mean relative L2 (%) | Std. dev. (%) | Mean max abs. error | Mean training time (s) | Parameters |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 2 (0, 1) | 7.3961 | 1.9208 | 0.125438 | 368.51 | 12,801 |
| Fourier features | 2 (0, 1) | 2.3207 | 0.6151 | 0.053616 | 630.50 | 20,801 |
| Adaptive loss | 1 (0) | 9.3168 | — | 0.145292 | 258.97 | 12,801 |

The full aggregated values are in [summary.csv](./figures/summary.csv).

## Figures

![Mean relative L2 error by method](./figures/ablation_bar_chart.png)

![Training loss curves for available seed 0 runs](./figures/ablation_loss_curves.png)

![Prediction, exact solution, and error maps for completed seed 0 runs](./figures/ablation_heatmaps.png)

## Honest analysis

Fourier features lowered the measured mean relative L2 error compared with
baseline (2.3207% versus 7.3961%) across the two completed seeds, but increased
mean training time (630.50 s versus 368.51 s) and parameter count. Its average
error remains above the project's 2% target; one of its two runs was below
that target and the other was above it.

The adaptive-loss result is not a valid test of adaptive weighting:
`adaptive_loss_enabled` is set in its saved config, but the training loop does
not use that flag or call `AdaptiveLossBalancer`. Its recorded error also
matches baseline seed 0 exactly. No conclusion that adaptive weighting helps
or hurts can be drawn from this run.

There are no completed metrics for Fourier-plus-adaptive or RAR in the
available experiment outputs, so their effectiveness is unknown. The
one-seed adaptive result also cannot establish seed-to-seed variability.
