# 30-Day Improvement Roadmap: `pinn-heat-equation-2d`

A structured 30-day engineering and scientific computing plan to elevate this 2D Heat Equation PINN into a scholarship-grade research repository.

- **Day 1**: Audit, baseline, and engineering foundation (ROADMAP, `.gitignore`, `requirements-dev.txt`, `pyproject.toml`, ruff, seed utility, logging, docstrings, unit tests, error metrics, Makefile, README/STRUCTURE sync).
- **Day 2**: Reproducibility & Config Management (YAML config loader, CLI overrides, deterministic sampling, experiment directory versioning).
- **Day 3** [x]: Code Quality & Static Analysis (Fourier features, adaptive loss balancing, LR scheduler options, `history.csv`, `docs/BASELINE.md`).
- **Day 4** [x]: Core Unit Tests Expansion (`pytest` fixtures, autograd graph integrity tests, boundary/IC edge cases, config validation tests, and resumable ablation execution).
- **Day 5** [x]: Residual-Based Adaptive Sampling (RAR) (uniform candidate pool, PDE residual ranking, periodic top-k additions, and a capped adaptive set; the originally planned FDM baseline remains future work).
- **Day 6** [x]: FDM Baseline & Diagnostics (stable FTCS solver, PINN/FDM/exact error and runtime comparison, per-step error plot, compact PINN/exact GIF, and CI).
- **Day 7** [x]: Week 1 checkpoint (repo hygiene, measured-results documentation, citation metadata, lightweight hooks, and configuration-load coverage).
- **Day 8**: Loss Balancing I (connect and test the existing adaptive-loss option; compare static and gradient-norm weighting).
- **Day 9** [x]: Hard-constraint initial/boundary enforcement, manufactured source forcing, multi-mode initial conditions, and matched/separate variant reporting (experiment measurements pending).
- **Day 10**: Architecture Improvements (residual connections and Sine/GELU ablations against the existing MLP and Fourier-feature baselines).
- **Day 11**: Sampling Strategies I (Latin Hypercube Sampling and Sobol sequences vs. uniform random).
- **Day 12**: Sampling Strategies II (extend the existing RAR sampler with Residual-based Adaptive Distribution / RAR-G).
- **Day 13**: Optimization (Adam + L-BFGS two-stage training and scheduler comparisons; scheduler options already exist).
- **Day 14**: Hard Boundary & Initial Condition Enforcement (distance-function ansatz $T(x,y,t) = x(1-x)y(1-y)t \hat{T}_\theta + T_0$).
- **Day 15**: Mid-Point Benchmark & Ablation Study (compare baseline MLP vs. Fourier + L-BFGS + RAD).
- **Day 16**: Generalization to Multi-Mode Initial Conditions ($T_0 = \sum a_{mn} \sin(m\pi x)\sin(n\pi y)$).
- **Day 17**: Generalization to Neumann / Robin Boundary Conditions (insulated edges and convective cooling).
- **Day 18**: Parameterized PINN (learnable/input thermal diffusivity $\alpha \in [0.005, 0.05]$).
- **Day 19**: Inverse Problem (inferring unknown $\alpha$ from sparse noisy sensor observations).
- **Day 20**: Visualizations I (high-res spatial error heatmaps, temporal error evolution curves).
- **Day 21**: Visualizations II (collocation point density plots, gradient norm diagnostics, interactive/clean GIFs).
- **Day 22**: Performance & CPU Profiling (autograd bottleneck profiling, `torch.compile` / JIT evaluation on CPU).
- **Day 23**: Inference & Export (ONNX export and verification against PyTorch outputs).
- **Day 24**: Experiment Tracking (lightweight JSON/CSV experiment logger and comparison table generator).
- **Day 25**: Continuous Integration (GitHub Actions workflow for `pytest`, `ruff`, and smoke test).
- **Day 26**: Packaging & CLI Polish (`pip install -e .`, clean entrypoints `pinn-train`, `pinn-eval`, `pinn-viz`).
- **Day 27**: Comprehensive Test Suite & Coverage (`pytest-cov` > 85% coverage on `src/`).
- **Day 28**: Full Reproducible Benchmark Run (final 5000+ epoch + L-BFGS run, FDM comparison, full metrics).
- **Day 29**: Final Report & Documentation (`docs/REPORT.md` with methodology, ablations, and physics analysis).
- **Day 30**: Final Polish & Portfolio Review (README finalization, clean git history check, release tag).

- **Day 12** [x]: Experiment queue runner (`scripts/run_queue.py`), periodic `eval_every` convergence logging, residual heatmap & inference benchmark scripts, `docs/REPORT.md` audit.

- **Day 13** [x]: Homogeneous Neumann BC variant (`problem.bc_type: neumann`), cosine-mode exact solution, unit tests, `configs/experiments/neumann.yaml`, and queue registration.
