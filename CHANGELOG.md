# Changelog

All notable project changes are documented here. The project follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added

- **Day 1:** Centralized configuration, reproducible utilities, automated
  tests, and common project commands.
- **Day 2:** YAML configuration loading, CLI overrides, and run-directory
  support.
- **Day 3:** Optional Fourier features, adaptive-loss configuration,
  scheduler options, and ablation tooling.
- **Day 4:** Expanded physics, configuration, and experiment-runner tests.
- **Day 5:** Optional residual-based adaptive collocation sampling.
- **Day 6:** Finite-difference comparison tools, diagnostic visualizations,
  compact animation generation, and continuous integration.
- **Day 7:** Week-one documentation, citation metadata, config-load coverage,
  and generated-artifact hygiene.
- **Day 9:** Optional hard initial/boundary constraints, manufactured source
  forcing, multi-mode initial conditions, and separate matched-result reports.

### Changed

- Refreshed the README and added a research report draft based on recorded
  ablation results.

## [0.2.0] - 2026-12-20 (Days 8-11)
- Added Day 8-10 features (inverse problem, hard constraints, source forcing, multi-mode IC, activation options, L-BFGS fine-tuning, OAT hyperparameter sweep).
- Aggregated Day 4 ablation results into `docs/ablation_summary.csv` and documented real metrics in `docs/REPORT.md`.
- Marked `v0.2.0` Week 2 checkpoint.

## [Day 12] - 2026-12-22
- Added `scripts/run_queue.py` (resumable overnight queue runner with `--dry-run`, `--max-minutes`, `--only`) and `Makefile` targets `queue` / `queue-dry`.
- Added optional `eval_every` periodic relative L2 logging to `history.csv` (default `0` = off).
- Added diagnostic scripts: `plot_convergence.py`, `plot_residual.py`, `benchmark_inference.py`.
- Audited `docs/REPORT.md` so every number includes epochs and seeds and 1,000-epoch ablations are labeled short-budget.

## [Day 13] - 2026-12-24
- Added homogeneous Neumann boundary condition variant (`problem.bc_type: neumann`) with autograd normal-derivative BC loss.
- Added cosine-mode analytical solution for Neumann BCs and rejected `hard_constraints.enabled=True` with Neumann BCs.
- Added `tests/test_neumann.py`, `configs/experiments/neumann.yaml`, and registered the `neumann` group in `scripts/run_queue.py`.
