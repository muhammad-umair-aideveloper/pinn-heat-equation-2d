# 2D Heat Equation PINN

A reproducible PyTorch physics-informed neural network (PINN) for the transient 2D heat equation, with optional Fourier features and residual-adaptive collocation.

[![CI](https://github.com/muhammad-umair-aideveloper/pinn-heat-equation-2d/actions/workflows/ci.yml/badge.svg)](https://github.com/muhammad-umair-aideveloper/pinn-heat-equation-2d/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

![Measured ablation comparison](docs/figures/ablation_bar_chart.png)

## Problem

Heat diffusion evolves temperature according to the 2D heat equation on a unit-square domain, with zero-temperature edges and a smooth sinusoidal initial field. A PINN represents temperature with a neural network and trains it to satisfy the PDE, initial condition, and boundary conditions using automatic differentiation rather than labeled solution data.

## Measured ablation results

Values below are the recorded mean relative L2 errors across completed seeds; the adaptive-loss run is not a valid weighting experiment because that option is not connected to the training loop.

| Method | Completed seeds | Mean relative L2 error (%) |
|---|---:|---:|
| Baseline | 2 | 7.3961 |
| Fourier features | 2 | 2.3207 |
| Adaptive loss (invalid run) | 1 | 9.3168 |

See [the ablation report](docs/ABLATIONS.md) for per-method caveats and [the draft report](docs/REPORT.md) for the current study summary. PINN/FDM comparison measurements: TBD.

## Method

The default network is a four-hidden-layer, 64-unit `tanh` MLP. Its weighted objective combines the PDE residual, initial condition, and four zero-Dirichlet boundaries. Fourier features, adaptive loss weighting, schedulers, and residual-based adaptive sampling are optional; default training settings remain unchanged.

## Problem variants

The Day 9 options are disabled by default, so the existing single-mode,
unforced training setup remains the default. Start from
`configs/default.yaml` and enable only the option being studied.

Hard constraints analytically enforce the configured initial condition and
homogeneous Dirichlet boundaries; the corresponding penalty losses are skipped:

```yaml
model:
  hard_constraints:
    enabled: true
```

The manufactured-source variant uses the same initial field with an
exponentially decaying reference solution and its closed-form forcing:

```yaml
problem:
  source:
    enabled: true
```

Multi-mode initial data is configured as a list of `(m, n, amplitude)` entries.
The analytical reference is the sum of heat-equation modes, each decaying at
its own eigenvalue:

```yaml
problem:
  ic:
    modes:
      - {m: 1, n: 1, amplitude: 1.0}
      - {m: 2, n: 1, amplitude: 0.25}
```

Each variant is evaluated against its own analytical reference. Hard-constraint
comparisons are paired with baseline runs using the same seeds and epoch
counts; source and multi-mode results are reported separately.

| Variant | Measured results |
|---|---|
| Hard constraints vs baseline | TBD |
| Manufactured source | TBD |
| Multi-mode initial condition | TBD |

## Quick start

In Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python src/train.py --config configs/default.yaml
python src/evaluate.py --run-dir results
```

For local checks, install the development dependencies and optionally enable the lightweight hooks:

```powershell
pip install -r requirements-dev.txt
pre-commit install
make test
make lint
```

## Project structure

```text
configs/       Default and experiment YAML configurations
docs/          Roadmap, baseline, report, and ablation results
docs/figures/  Small figures used by project documentation
scripts/       Ablation, FDM comparison, and visualization utilities
src/           PINN model, physics losses, sampling, training, evaluation
tests/         Unit and integration tests
results/       Retained summary metrics and loss plot
```

## Limitations

The benchmark covers a single smooth initial mode on a regular domain. Fourier features improved the measured mean error relative to baseline but remained above the project's 2% target. The adaptive-loss result is not interpretable, and PINN/FDM comparison measurements remain TBD. Further work should validate adaptive weighting, complete RAR/Fourier-adaptive runs, and extend the physical setup.

## License

MIT; see [LICENSE](LICENSE).

## 9. Hyperparameter Study
See [docs/HYPERPARAMETERS.md](docs/HYPERPARAMETERS.md) for the one-at-a-time sensitivity study setup and sweep commands.

## 10. Reproduce Overnight
Preview the pending experiment queue without training:
```powershell
.venv\Scripts\python.exe scripts/run_queue.py --dry-run
```
Run the resumable overnight queue with a time budget (stops gracefully after the current run):
```powershell
.venv\Scripts\python.exe scripts/run_queue.py --epochs 2000 --seeds 0 --max-minutes 180
```

### Neumann Boundary Condition Variant
Enable zero normal derivative (`du/dn = 0`) on all four edges with cosine-mode IC/exact reference:
```yaml
problem:
  bc_type: neumann
```
Run with `configs/experiments/neumann.yaml` (compared only against its own cosine-mode exact solution). **Results**: `TBD` until run.
