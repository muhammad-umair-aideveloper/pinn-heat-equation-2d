"""Evaluation script for 2D Heat Equation PINN.

Loads the trained model weights from results/pinn.pt, evaluates the solution on a
50x50 spatial grid at t = 0.0, 0.25, 0.5, and 1.0, and computes the relative L2 error
against the exact analytical solution:
    T(x, y, t) = sin(pi * x) * sin(pi * y) * exp(-2 * pi^2 * alpha * t)

Outputs the results to stdout and saves a Markdown summary table into results/metrics.md.
"""

import argparse
import json
import platform
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

# Ensure project root is in sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import PINNConfig, load_config
from src.metrics import compute_error_summary
from src.model import HeatPINN
from src.utils import get_logger, load_checkpoint, resolve_device
from src.visualize import exact_solution_np

logger = get_logger("pinn.evaluate")


def evaluate_relative_l2_errors(
    model: torch.nn.Module,
    config: PINNConfig,
    device: torch.device,
) -> Dict[float, Dict[str, float]]:
    """Compute relative L2 errors across specified evaluation times on an NxN grid.

    Relative L2 error formula:
        ||T_pred - T_exact||_2 / ||T_exact||_2

    Args:
        model: Trained HeatPINN model.
        config: Configuration containing grid size, bounds, alpha, and eval times.
        device: Device where model resides.

    Returns:
        Dictionary mapping each evaluation time t to its error metrics.
    """
    model.eval()
    n_grid = config.eval_grid_size
    x_vals = np.linspace(config.x_min, config.x_max, n_grid)
    y_vals = np.linspace(config.y_min, config.y_max, n_grid)
    X, Y = np.meshgrid(x_vals, y_vals)

    x_flat = torch.from_numpy(X.flatten().astype(np.float32)).unsqueeze(1).to(device)
    y_flat = torch.from_numpy(Y.flatten().astype(np.float32)).unsqueeze(1).to(device)

    results: Dict[float, Dict[str, float]] = {}

    with torch.no_grad():
        for t in config.eval_times:
            t_flat = torch.full_like(x_flat, float(t))
            xyt = torch.cat([x_flat, y_flat, t_flat], dim=1)

            pred_flat = model(xyt).cpu().numpy().flatten()
            T_pred = pred_flat.reshape((n_grid, n_grid))
            T_exact = exact_solution_np(X, Y, t, config.alpha)

            summary = compute_error_summary(T_pred, T_exact)
            summary["l2_exact"] = float(np.linalg.norm(T_exact))
            results[t] = summary

    return results


def write_metrics_markdown(
    results: Dict[float, Dict[str, float]],
    config: PINNConfig,
    checkpoint_meta: Dict,
    save_path: Path,
) -> None:
    """Format and save evaluation metrics as a GitHub-flavored Markdown table.

    Args:
        results: Dictionary of computed error metrics per time.
        config: PINNConfig instance.
        checkpoint_meta: Metadata from saved pinn.pt checkpoint.
        save_path: File path to save results/metrics.md.
    """
    save_path.parent.mkdir(parents=True, exist_ok=True)

    cpu_name = platform.processor() or platform.machine()
    python_ver = platform.python_version()
    torch_ver = torch.__version__
    train_time = checkpoint_meta.get("training_time_seconds", 0.0)

    lines: List[str] = [
        "# PINN Heat Equation 2D - Evaluation Metrics",
        "",
        "## Experimental Setup",
        f"- **Hardware (CPU)**: {cpu_name}",
        f"- **Operating System**: {platform.system()} {platform.release()}",
        f"- **Python Version**: {python_ver}",
        f"- **PyTorch Version**: {torch_ver}",
        f"- **Spatial Resolution**: {config.eval_grid_size} x {config.eval_grid_size} uniform grid",
        f"- **Thermal Diffusivity (alpha)**: {config.alpha}",
        f"- **Training Epochs**: {config.epochs}",
        f"- **Collocation Points**: {config.n_collocation_pde} interior, "
        f"{config.n_collocation_ic} IC, {config.n_collocation_bc} BC",
        f"- **Training Time**: {train_time:.2f} s",
        "",
        "## Relative $L_2$ Error vs Exact Solution",
        "",
        "Exact solution: $T(x, y, t) = \\sin(\\pi x) \\sin(\\pi y) \\exp(-2 \\pi^2 \\alpha t)$",
        "",
        "| Time ($t$) | Relative $L_2$ Error (%) | Max Absolute Error | "
        "Mean Absolute Error | Status |",
        "|:---:|:---:|:---:|:---:|:---:|",
    ]

    all_below_target = True
    for t, m in results.items():
        pct = m["rel_l2_error_pct"]
        status = "PASSED (< 2%)" if pct < 2.0 else "ABOVE TARGET"
        if pct >= 2.0:
            all_below_target = False
        lines.append(
            f"| {t:.2f} | {pct:.4f}% | {m['max_abs_error']:.6f} | "
            f"{m['mean_abs_error']:.6f} | {status} |"
        )

    lines.append("")
    mean_rel_error = np.mean([m["rel_l2_error_pct"] for m in results.values()])
    lines.append(f"**Mean Relative $L_2$ Error across all snapshots**: **{mean_rel_error:.4f}%**")
    lines.append("")
    if all_below_target:
        lines.append(
            "> [!NOTE]\n> All evaluation snapshots met the scholarship target "
            "of relative $L_2$ error < 2.0%."
        )
    else:
        lines.append(
            "> [!WARNING]\n> Some evaluation snapshots exceed 2.0%. "
            "Fine-tuning or extended training recommended."
        )

    with open(save_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    logger.info("Evaluation metrics successfully written to: %s", save_path)


def run_evaluation(config: Optional[PINNConfig] = None) -> Dict[float, Dict[str, float]]:
    """Load trained checkpoint and perform evaluation."""
    if config is None:
        config = PINNConfig()

    device = resolve_device(config.device)
    checkpoint = load_checkpoint(config.model_path, device)
    model = HeatPINN(
        input_dim=config.input_dim,
        hidden_dim=config.hidden_dim,
        num_hidden_layers=config.num_hidden_layers,
        output_dim=config.output_dim,
        fourier_features_enabled=config.fourier_features_enabled,
        fourier_num_features=config.fourier_num_features,
        fourier_sigma=config.fourier_sigma,
        seed=config.seed,
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])
    logger.info("Loaded trained checkpoint from: %s", config.model_path)

    results = evaluate_relative_l2_errors(model, config, device)

    print("\n================ EVALUATION SUMMARY ================")
    print(f"{'Time (t)':>10} | {'Rel L2 Error (%)':>18} | {'Max Abs Error':>15} | {'Status':>12}")
    print("-" * 65)
    for t, m in results.items():
        status = "PASSED" if m["rel_l2_error_pct"] < 2.0 else "FAILED"
        print(
            f"{t:10.2f} | {m['rel_l2_error_pct']:17.4f}% | "
            f"{m['max_abs_error']:15.6f} | {status:>12}"
        )
    print("====================================================\n")

    write_metrics_markdown(results, config, checkpoint, config.metrics_path)
    metrics_json_path = config.results_dir / "metrics.json"
    existing: Dict = {}
    if metrics_json_path.exists():
        with open(metrics_json_path, "r", encoding="utf-8") as f:
            existing = json.load(f)
    existing.update(
        {
            "mean_rel_l2_pct": float(np.mean([m["rel_l2_error_pct"] for m in results.values()])),
            "max_abs_error": float(np.max([m["max_abs_error"] for m in results.values()])),
            "mean_abs_error": float(np.mean([m["mean_abs_error"] for m in results.values()])),
        }
    )
    with open(metrics_json_path, "w", encoding="utf-8") as f:
        json.dump(existing, f, indent=2)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate 2D Heat Equation PINN.")
    parser.add_argument(
        "--run-dir", type=Path, default=None, help="Run directory containing pinn.pt"
    )
    args = parser.parse_args()
    if args.run_dir is not None and (args.run_dir / "config.yaml").exists():
        cfg = load_config(args.run_dir / "config.yaml")
    else:
        cfg = PINNConfig()
    if args.run_dir is not None:
        cfg.results_dir = args.run_dir
        cfg.model_path = args.run_dir / "pinn.pt"
        cfg.metrics_path = args.run_dir / "metrics.md"
    run_evaluation(cfg)
