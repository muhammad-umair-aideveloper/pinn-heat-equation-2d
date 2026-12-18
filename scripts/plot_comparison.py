"""Generate comparison plots and heatmaps from ablation experiment results."""

import argparse
import csv
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.config import PINNConfig, load_config
from src.model import build_model
from src.utils import load_checkpoint
from src.visualize import exact_solution_np

METHODS = ["baseline", "fourier", "adaptive", "fourier_adaptive"]


def plot_day9_comparisons(figures_dir: Path, results_dir: Path) -> None:
    """Plot hard-constraint and problem-variant tables as separate figures."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    for filename, title in (
        ("day9_hard_constraints.csv", "Baseline vs Hard Constraints (Matched Runs)"),
        ("day9_problem_variants.csv", "Problem Variants (Own Exact References)"),
    ):
        csv_path = results_dir / filename
        if not csv_path.exists():
            continue
        methods, means, stds = [], [], []
        with open(csv_path, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                methods.append(row["method"])
                means.append(float(row["rel_l2_mean_pct"]))
                stds.append(float(row["rel_l2_std_pct"]))
        if not methods:
            continue
        fig, ax = plt.subplots(figsize=(7, 4.5), dpi=150)
        ax.bar(np.arange(len(methods)), means, yerr=stds, capsize=5)
        ax.set_xticks(np.arange(len(methods)), methods)
        ax.set_ylabel("Relative $L_2$ error (%)")
        ax.set_title(title)
        ax.grid(axis="y", linestyle="--", alpha=0.5)
        fig.tight_layout()
        fig.savefig(figures_dir / filename.replace(".csv", ".png"), dpi=150)
        plt.close(fig)


def plot_bar_chart(summary_csv: Path, save_path: Path) -> None:
    """Plot bar chart of mean relative L2 error (%) with std error bars."""
    methods, means, stds = [], [], []
    with open(summary_csv, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            methods.append(row["method"])
            means.append(float(row["rel_l2_mean_pct"]))
            stds.append(float(row["rel_l2_std_pct"]))

    plt.figure(figsize=(8, 5), dpi=150)
    x = np.arange(len(methods))
    plt.bar(x, means, yerr=stds, capsize=5, color=["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"])
    plt.xticks(x, methods, fontsize=11)
    plt.ylabel("Relative $L_2$ Error (%)", fontsize=12)
    plt.title("Ablation Study: Mean Relative $L_2$ Error (± Std)", fontsize=13, fontweight="bold")
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_overlaid_loss_curves(input_root: Path, save_path: Path, seed: int = 0) -> None:
    """Plot overlaid total loss curves from history.csv for each method."""
    plt.figure(figsize=(9, 5), dpi=150)
    for method in METHODS:
        csv_path = input_root / f"{method}_seed{seed}" / "history.csv"
        if not csv_path.exists():
            continue
        epochs, losses = [], []
        with open(csv_path, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                epochs.append(float(row["epoch"]))
                losses.append(float(row["loss_total"]))
        plt.semilogy(epochs, losses, label=method, linewidth=1.8)

    plt.xlabel("Epoch", fontsize=12)
    plt.ylabel("Total Loss (log scale)", fontsize=12)
    plt.title(f"Training Loss Convergence Comparison (seed={seed})", fontsize=13, fontweight="bold")
    plt.grid(True, which="both", linestyle="--", alpha=0.5)
    plt.legend(fontsize=10)
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_method_heatmaps(
    input_root: Path, save_path: Path, seed: int = 0, t_val: float = 0.5, n_grid: int = 50
) -> None:
    """Plot prediction vs exact vs absolute error heatmaps for each method."""
    x_vals = np.linspace(0.0, 1.0, n_grid)
    y_vals = np.linspace(0.0, 1.0, n_grid)
    X, Y = np.meshgrid(x_vals, y_vals)
    xf = torch.from_numpy(X.flatten().astype(np.float32)).unsqueeze(1)
    yf = torch.from_numpy(Y.flatten().astype(np.float32)).unsqueeze(1)
    tf = torch.full_like(xf, t_val)
    xyt = torch.cat([xf, yf, tf], dim=1)

    fig, axes = plt.subplots(len(METHODS), 3, figsize=(12, 3.5 * len(METHODS)), dpi=120)
    for row_idx, method in enumerate(METHODS):
        run_dir = input_root / f"{method}_seed{seed}"
        cfg: PINNConfig = load_config(run_dir / "config.yaml")
        T_exact = exact_solution_np(X, Y, t_val, cfg.alpha, cfg)
        cp = load_checkpoint(run_dir / "pinn.pt", torch.device("cpu"))
        model = build_model(cfg)
        model.load_state_dict(cp["model_state_dict"])
        model.eval()
        with torch.no_grad():
            T_pred = model(xyt).numpy().reshape((n_grid, n_grid))
        err = np.abs(T_pred - T_exact)

        for col_idx, (data, title, cmap, vmax) in enumerate(
            [
                (T_pred, f"{method} Pred (t={t_val})", "inferno", 1.0),
                (T_exact, f"Exact (t={t_val})", "inferno", 1.0),
                (err, f"Abs Error (max={err.max():.3f})", "viridis", 0.05),
            ]
        ):
            ax = axes[row_idx, col_idx]
            im = ax.imshow(
                data,
                extent=[0, 1, 0, 1],
                origin="lower",
                cmap=cmap,
                vmin=0.0,
                vmax=vmax,
            )
            ax.set_title(title, fontsize=10)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot ablation comparison figures.")
    parser.add_argument("--input-root", type=Path, default=Path("results/ablations"))
    parser.add_argument("--summary-csv", type=Path, default=Path("results/summary.csv"))
    parser.add_argument("--figures-dir", type=Path, default=Path("docs/figures"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--day9", action="store_true", help="Plot Day 9 result tables only")
    args = parser.parse_args()

    if args.day9:
        plot_day9_comparisons(args.figures_dir, args.summary_csv.parent)
        print(f"Saved Day 9 comparison figures to {args.figures_dir}")
        raise SystemExit(0)

    plot_bar_chart(args.summary_csv, args.figures_dir / "ablation_bar_chart.png")
    plot_overlaid_loss_curves(
        args.input_root, args.figures_dir / "ablation_loss_curves.png", seed=args.seed
    )
    plot_method_heatmaps(
        args.input_root, args.figures_dir / "ablation_heatmaps.png", seed=args.seed
    )
    print(f"Saved comparison figures to {args.figures_dir}")
