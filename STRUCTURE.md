# Project Structure: `pinn-heat-equation-2d`

Physics-Informed Neural Network (PINN) that solves the 2D heat equation
without any dataset.

PDE: dT/dt = alpha * (d2T/dx2 + d2T/dy2), on x, y in [0,1], t in [0,1], alpha = 0.01

## Folder layout

```
pinn-heat-equation-2d/
├── README.md              # Project overview, results table, how to run
├── AGENTS.md              # Rules for the AI coding agent
├── STRUCTURE.md           # This file
├── CHANGELOG.md           # Week-one development summary
├── CITATION.cff           # Citation metadata
├── .pre-commit-config.yaml # Lightweight Ruff hooks
├── docs/
│   ├── ROADMAP.md         # 30-day improvement plan
│   ├── BASELINE.md        # Baseline config, seed, runtime, and metrics
│   ├── ABLATIONS.md       # Measured ablation results and caveats
│   ├── REPORT.md          # Draft scientific report
│   ├── summary.csv        # Aggregated ablation measurements
│   └── figures/           # Curated small ablation figures
├── .github/
│   └── workflows/
│       └── ci.yml         # Python 3.11 lint and fast-test workflow
├── configs/
│   ├── default.yaml       # Default YAML hyperparameters; adaptive sampling disabled
│   └── experiments/
│       ├── baseline.yaml
│       ├── adaptive.yaml
│       ├── fourier.yaml
│       ├── fourier_adaptive.yaml
│       ├── rar.yaml       # Residual-adaptive collocation experiment
│       ├── hard_constraints.yaml
│       ├── source_term.yaml
│       └── multimode_ic.yaml
├── requirements.txt       # Pinned runtime dependencies
├── requirements-dev.txt   # Pinned dev dependencies (pytest, ruff)
├── pyproject.toml         # Ruff and pytest configuration
├── Makefile               # Common tasks, including a help target
├── .gitignore             # Files git must ignore
├── LICENSE                # MIT license
├── src/
│   ├── config.py          # All hyperparameters in one place
│   ├── model.py           # PINN network: (x, y, t) -> T
│   ├── fourier_features.py # Optional Random Fourier Features embedding
│   ├── physics_loss.py    # PDE + initial + boundary losses (autograd)
│   ├── sampling.py        # Uniform candidates and residual-adaptive point selection
│   ├── fdm.py             # Stable explicit FTCS reference solver
│   ├── metrics.py         # Relative L2 and max absolute error metrics
│   ├── solutions.py       # Analytical problem references and source forcing
│   ├── utils.py           # Global seed and logging helpers
│   ├── train.py           # Training loop, saves model and loss curve
│   ├── evaluate.py        # Relative L2 error vs exact solution
│   └── visualize.py       # Creates the heat evolution GIF
├── tests/
│   ├── test_physics_loss.py       # PDE/IC/BC zero-residual unit tests
│   ├── test_fdm.py                # FDM accuracy and stability tests
│   ├── test_visual_outputs.py     # Compact GIF output test
│   ├── test_model_and_metrics.py  # Model shape, seed, and metrics tests
│   ├── test_config.py             # YAML config loader, CLI overrides, and all-config smoke test
│   ├── test_sampling.py           # RAR domain, residual ranking, and cap tests
│   ├── test_experiment_runner.py  # Resumable ablation runner tests
│   ├── test_fourier_features.py   # Fourier feature embedding tests
│   ├── test_adaptive_and_scheduler.py # Adaptive loss and scheduler tests
│   └── test_core_unit_cases.py # Additional PDE, BC, and IC cases
├── scripts/
│   ├── run_experiments.py # Resumable ablation runner with per-run logs
│   ├── compare_fdm.py     # PINN, finite-difference, and exact comparison
│   └── make_gif.py        # Compact two-panel PINN-versus-exact animation
└── results/
    └── metrics.md         # Retained evaluation summary; generated runs are ignored
```

## What each file does

| File | Responsibility |
|---|---|
| `src/config.py` | Physics and training settings, including disabled-by-default hard constraints, source forcing, and initial sine modes. |
| `src/model.py` | MLP with an optional hard-constraint output transform; Xavier initialization. |
| `src/physics_loss.py` | Computes autograd PDE derivatives, optional source residual, and weighted PDE/IC/BC losses. |
| `src/solutions.py` | Computes configured analytical reference fields, initial modes, and manufactured source. |
| `src/sampling.py` | Samples candidate coordinates uniformly, ranks them by absolute PDE residual, and merges the highest-scoring points subject to a configured cap. |
| `src/fdm.py` | Solves the configured 2D heat equation with explicit FTCS and rejects requested time steps above its stability limit. |
| `src/train.py` | Adam optimizer, new random collocation points every epoch, optional residual-adaptive additions when enabled, logs each loss term every 100 epochs, saves `results/pinn.pt` and `results/loss_curve.png`. |
| `src/evaluate.py` | Compares the PINN with its configured exact reference and writes relative L2 error to the run metrics. |
| `src/visualize.py` | Builds `results/heat_evolution.gif`: 3 panels (PINN, exact, absolute error), shared colorbar, 40 frames, time in the title. |
| `scripts/compare_fdm.py` | Compares the best available PINN checkpoint, FTCS, and analytical solution; writes `comparison.json`, `comparison.png`, and `error_vs_time.png` to a run directory. |
| `scripts/make_gif.py` | Writes a compact two-panel PINN-versus-exact GIF, capped at 2 MB. |
| `.github/workflows/ci.yml` | Runs Ruff and tests not marked `slow` on Python 3.11 with CPU-only PyTorch. |

## Data flow

```
config.py ──► train.py ──► model.py + physics_loss.py ──► results/pinn.pt
                  │
                  └──► sampling.py (optional residual-adaptive points)
                                                              │
                                      ┌───────────────────────┴──────────┐
                                      ▼                                  ▼
                               evaluate.py                        visualize.py
                          results/metrics.md                results/heat_evolution.gif
                                      │
                                      ├──► compare_fdm.py + fdm.py
                                      │    comparison.json / PNGs
                                      └──► make_gif.py
                                           pinn_vs_exact.gif
```

## How to run (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

python src/train.py
python src/evaluate.py
python src/visualize.py
python scripts/compare_fdm.py --run-dir results
python scripts/make_gif.py --run-dir results
```

## Rules for this structure

- Do not add files or folders outside this layout without a reason.
- Keep paths relative to the repo root (use `pathlib.Path`).
- Optional features in `model.hard_constraints`, `problem.source`, and `sampling.adaptive` default to false.
- Keep generated checkpoints, raw run directories, logs, plots, and animations out of version control; curate small documentation figures under `docs/figures/`.
- Every change to any file gets its own conventional commit (see `AGENTS.md`).
