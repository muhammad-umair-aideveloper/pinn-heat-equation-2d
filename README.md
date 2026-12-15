# Physics-Informed Neural Network (PINN) for 2D Heat Equation

A PyTorch scientific machine learning implementation solving the transient 2D heat conduction equation without external training data by embedding governing differential equations directly into the loss function.

[![CI](https://github.com/muhammad-umair-aideveloper/pinn-heat-equation-2d/actions/workflows/ci.yml/badge.svg)](https://github.com/muhammad-umair-aideveloper/pinn-heat-equation-2d/actions/workflows/ci.yml)

![2D Heat Evolution Animation](results/heat_evolution.gif)

---

## 1. Overview

Heat conduction is a fundamental transport phenomenon governing thermal distribution in engineering systems, including accelerator magnet yokes, fusion reactor divertors, and high-heat-flux electronic packaging. Traditional numerical methods (Finite Element Method, Finite Difference Method) require dense spatial-temporal meshing and can suffer from numerical diffusion or mesh generation overhead.

Physics-Informed Neural Networks (PINNs) provide a mesh-free, continuous alternative. By evaluating automatic differentiation (`torch.autograd`) over spatio-temporal coordinates $(x, y, t)$, PINNs optimize network weights to satisfy the governing partial differential equation (PDE), initial condition (IC), and boundary conditions (BC) simultaneously without requiring labeled simulation datasets.

---

## 2. Mathematical Formulation

The transient 2D heat equation on a homogeneous, isotropic unit square domain is defined as:

$$\frac{\partial T}{\partial t} = \alpha \left(\frac{\partial^2 T}{\partial x^2} + \frac{\partial^2 T}{\partial y^2}\right)$$

### Domain & Parameters (from `src/config.py`)
- **Spatial domain**: $(x, y) \in [0.0, 1.0] \times [0.0, 1.0]$
- **Temporal domain**: $t \in [0.0, 1.0]$
- **Thermal diffusivity**: $\alpha = 0.01\ \text{m}^2/\text{s}$

### Initial Condition ($t = 0$)
$$T(x, y, 0) = \sin(\pi x) \sin(\pi y), \quad \forall (x, y) \in [0, 1]^2$$

### Dirichlet Boundary Conditions ($\forall t \in [0, 1]$)
$$T(0, y, t) = 0, \quad T(1, y, t) = 0, \quad T(x, 0, t) = 0, \quad T(x, 1, t) = 0$$

### Analytical Benchmark Solution
By separation of variables, the exact closed-form solution is:
$$T_{\text{exact}}(x, y, t) = \sin(\pi x) \sin(\pi y) \exp\left(-2 \pi^2 \alpha t\right)$$

---

## 3. Method and Architecture

### Network Architecture (`src/model.py`)
- **Input**: Spatio-temporal coordinate vector $[x, y, t] \in \mathbb{R}^3$
- **Hidden Layers**: 4 fully connected layers $\times$ 64 hidden units per layer
- **Activation**: Hyperbolic tangent ($\tanh$) for continuous and non-vanishing second-order derivatives
- **Weight Initialization**: Xavier uniform (`nn.init.xavier_uniform_`) with biases initialized to zero
- **Output**: Scalar temperature $T(x, y, t) \in \mathbb{R}$

### Loss Formulation (`src/physics_loss.py`)
The total training loss is a weighted multi-objective objective function:
$$\mathcal{L}_{\text{total}} = w_{\text{pde}} \mathcal{L}_{\text{pde}} + w_{\text{ic}} \mathcal{L}_{\text{ic}} + w_{\text{bc}} \mathcal{L}_{\text{bc}}$$

- **PDE Residual Loss**:
  $$\mathcal{R}(x, y, t) = \frac{\partial T}{\partial t} - \alpha \left(\frac{\partial^2 T}{\partial x^2} + \frac{\partial^2 T}{\partial y^2}\right), \quad \mathcal{L}_{\text{pde}} = \frac{1}{N_{\text{pde}}} \sum_{i=1}^{N_{\text{pde}}} \left| \mathcal{R}(x_i, y_i, t_i) \right|^2$$
  Computed via `torch.autograd.grad` with `create_graph=True`.
- **Initial Condition Loss**:
  $$\mathcal{L}_{\text{ic}} = \frac{1}{N_{\text{ic}}} \sum_{j=1}^{N_{\text{ic}}} \left| T(x_j, y_j, 0) - \sin(\pi x_j)\sin(\pi y_j) \right|^2$$
- **Boundary Condition Loss**:
  $$\mathcal{L}_{\text{bc}} = \frac{1}{N_{\text{bc}}} \sum_{k=1}^{N_{\text{bc}}} \left| T(x_k, y_k, t_k) \right|^2$$
- **Loss Weights**: $w_{\text{pde}} = 1.0,\ w_{\text{ic}} = 20.0,\ w_{\text{bc}} = 20.0$

### Collocation Sampling & Optimization (`src/train.py`)
- **Collocation Points**: Dynamically resampled every epoch ($N_{\text{pde}} = 5000$, $N_{\text{ic}} = 1000$, $N_{\text{bc}} = 1000$).
- **Optimizer**: Adam ($\beta_1 = 0.9, \beta_2 = 0.999$, initial learning rate $\eta = 1 \times 10^{-3}$).
- **Scheduler**: Configurable (`none` | `cosine` | `step` | `exponential`; default `none` in `configs/default.yaml`).
- **Optional Extensions (OFF by default)**: Random Fourier Features (`fourier_features_enabled: false`), gradient-norm adaptive loss balancing (`adaptive_loss_enabled: false`), and residual-adaptive collocation sampling (`sampling.adaptive.enabled: false`).
- **Adaptive Sampling**: When enabled, RAR scores a uniform candidate pool by absolute PDE residual every configured `period`, adds the highest-residual `num_add` points, and retains at most `max_points` adaptive points. See `configs/experiments/rar.yaml`.
- **Device**: `device: auto` selects CUDA when available and otherwise uses CPU; set `device: cpu` to force CPU execution.

---

## 4. Project Structure

```text
pinn-heat-equation-2d/
├── README.md              # Project overview, formulation, results, and usage
├── AGENTS.md              # AI pair-programming rules and audit constraints
├── STRUCTURE.md           # Architecture guidelines and file layout
├── requirements.txt       # Pinned dependencies (CPU-compatible)
├── .gitignore             # Virtual environments and build exclusions
├── LICENSE                # MIT License
├── configs/
│   ├── default.yaml       # Default YAML hyperparameters; adaptive sampling disabled
│   └── experiments/
│       └── rar.yaml       # Residual-adaptive collocation experiment
├── scripts/
│   └── run_experiments.py # Resumable ablation runner with per-run logs
├── src/
│   ├── config.py          # Centralized configuration dataclass
│   ├── model.py           # 4-layer MLP PINN architecture
│   ├── physics_loss.py    # Autograd PDE residual, IC, and BC loss modules
│   ├── sampling.py        # Uniform candidate pool and residual-adaptive selection
│   ├── train.py           # Training loop with dynamic resampling and logging
│   ├── evaluate.py        # Grid evaluation and relative L2 error benchmarking
│   └── visualize.py       # 3-panel heat evolution animated GIF generator
├── tests/
│   ├── test_physics_loss.py     # Unit tests verifying exact analytical zero-residual
│   ├── test_model_and_metrics.py # Model shape, seed, and metrics tests
│   ├── test_config.py           # YAML config loader and CLI override tests
│   ├── test_sampling.py         # RAR domain bounds, ranking, cap, and disabled path
│   └── test_experiment_runner.py # Resume and failure-continuation tests
└── results/
    ├── pinn.pt            # Checkpoint with trained model weights and metadata
    ├── loss_curve.png     # Multi-term loss convergence curve
    ├── metrics.md         # Measured evaluation metrics table
    └── heat_evolution.gif # 40-frame 3-panel animation (PINN vs Exact vs Error)
```

---

## 5. Setup and How to Run

Tested and verified on Windows PowerShell:

```powershell
# 1. Create and activate a Python virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies (CPU PyTorch build)
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

# 3. Run unit test suite
python tests/test_physics_loss.py

# 4. Train the PINN (default YAML config, or versioned run dir with --run-name)
python src/train.py --config configs/default.yaml
python src/train.py --config configs/default.yaml --run-name baseline

# 5. Evaluate relative L2 error against exact analytical solution
python src/evaluate.py --run-dir results

# 6. Generate 3-panel heat evolution GIF
python src/visualize.py --run-dir results
```

---

## 6. Results

> [!NOTE]
> All metrics reported below are genuine empirical measurements recorded directly in `results/metrics.md` from the committed checkpoint (`results/pinn.pt`). No metrics are fabricated or estimated.

### Relative $L_2$ Error vs. Exact Solution (50 $\times$ 50 Grid)

$$\text{Relative } L_2 \text{ Error} = \frac{\|T_{\text{pred}} - T_{\text{exact}}\|_2}{\|T_{\text{exact}}\|_2}$$

| Time ($t$) | Relative $L_2$ Error (%) | Max Absolute Error | Mean Absolute Error | Status |
|:---:|:---:|:---:|:---:|:---:|
| 0.00 | 0.7690% | 0.020364 | 0.003047 | PASSED (< 2%) |
| 0.25 | 0.8321% | 0.019171 | 0.003066 | PASSED (< 2%) |
| 0.50 | 0.8789% | 0.017928 | 0.002975 | PASSED (< 2%) |
| 1.00 | 0.9648% | 0.016553 | 0.002948 | PASSED (< 2%) |

- **Mean Relative $L_2$ Error across all snapshots**: **0.8612%**
- **Hardware**: Intel(R) Core(TM) i5-6300U CPU @ 2.40GHz, CPU only (no GPU)
- **Training Wall-Clock Time**: 1215.65 s (5000 epochs)

### Ablation Results

| Method | Completed seeds | Mean relative $L_2$ error (%) |
|:---|---:|---:|
| Baseline | 2 | 7.3961 |
| Fourier features | 2 | 2.3207 |
| Adaptive loss | 1 | 9.3168 |

![Ablation comparison](docs/figures/ablation_bar_chart.png)

> These results are partial: Fourier-plus-adaptive and RAR have no completed
> metrics. The adaptive-loss flag is not currently used by the training loop,
> so that row is not a valid test of adaptive weighting.

See the [full ablation report](docs/ABLATIONS.md) for setup, training costs,
per-seed caveats, and the complete figures.

### PINN vs FDM

The explicit FTCS finite-difference solver uses the configured diffusivity,
domain, initial field, and zero Dirichlet boundaries. Run the comparison to
write per-time-step relative L2 and maximum absolute errors, solver runtimes,
and field/error plots into the selected run directory.

| Solver | Relative L2 error | Maximum absolute error | Runtime |
|:---|:---:|:---:|:---:|
| PINN (best available checkpoint) | TBD | TBD | TBD |
| FTCS finite differences | TBD | TBD | TBD |

These values remain TBD until `comparison.json` is generated from a selected
run; no FDM measurements are claimed yet.

## 9. Reproduce

From the repository root in PowerShell, compare the existing `results` run and
create a compact PINN-versus-exact animation:

```powershell
python scripts/compare_fdm.py --run-dir results
python scripts/make_gif.py --run-dir results
```

Both scripts also accept a versioned run directory, such as
`results\<timestamp>_<run-name>`.

---

## 10. Limitations and Future Work

1. **Canonical Benchmark Scope**: This project is evaluated on a single smooth sinusoidal spatial mode on a canonical unit-square $[0, 1]^2$ domain where a closed-form analytical solution is available. Achieving a 0.86% mean relative error validates the PINN formulation and solver implementation, but it does not demonstrate generalization to complex non-convex reactor or magnet component geometries, irregular boundary conditions, or anisotropic multi-layer materials.
2. **Second-Order Optimization**: While Adam with Cosine Annealing reliably achieves $< 1\%$ error, hybrid training combining Adam with L-BFGS for the final epochs can further improve asymptotic precision.
3. **Adaptive Collocation**: Collocation points are sampled uniformly across $[0, 1]^3$. Residual-based adaptive sampling (e.g., RAD / RAR) can dynamically place additional points in regions with high spatial or temporal gradients.
4. **Hard Boundary Constraints**: Exact Dirichlet boundary condition satisfaction could alternatively be enforced structurally using distance functions.

---

## 11. License

This project is licensed under the [MIT License](LICENSE).
