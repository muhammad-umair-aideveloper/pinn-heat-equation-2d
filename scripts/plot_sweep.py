"""Plot hyperparameter sweep panels (error vs value) and error vs runtime scatter."""

import argparse
import csv
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_sweep import SWEEP_SPACE


def plot_sweep_results(summary_csv: Path, figures_dir: Path) -> None:
    """Generate per-parameter error panels and error vs training time scatter."""
    rows: Dict[str, Dict[str, float]] = {}
    with open(summary_csv, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows[r["setting"]] = {
                "l2_mean": float(r["rel_l2_mean_pct"]),
                "l2_std": float(r["rel_l2_std_pct"]),
                "time_mean": float(r["train_time_mean_s"]),
            }

    figures_dir.mkdir(parents=True, exist_ok=True)
    params = list(SWEEP_SPACE.keys())
    fig, axes = plt.subplots(1, len(params), figsize=(4 * len(params), 4), dpi=130)

    for ax, param in zip(axes, params):
        _, values = SWEEP_SPACE[param]
        labels, means, stds = [], [], []
        for val in values:
            key = f"{param}_{val}" if f"{param}_{val}" in rows else "default"
            if key in rows:
                labels.append(str(val))
                means.append(rows[key]["l2_mean"])
                stds.append(rows[key]["l2_std"])
        ax.errorbar(range(len(labels)), means, yerr=stds, marker="o", capsize=4)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels)
        ax.set_title(param)
        ax.set_ylabel("Rel L2 Error (%)")
        ax.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(figures_dir / "sweep_panels.png", dpi=130)
    plt.close(fig)

    # Scatter: error vs training time
    plt.figure(figsize=(7, 5), dpi=130)
    for setting, vals in rows.items():
        plt.scatter(vals["time_mean"], vals["l2_mean"], s=60)
        plt.annotate(setting, (vals["time_mean"], vals["l2_mean"]), fontsize=8)
    plt.xlabel("Mean Training Time (s)")
    plt.ylabel("Mean Relative L2 Error (%)")
    plt.title("Hyperparameter Sweep: Error vs Training Time")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(figures_dir / "sweep_error_vs_time.png", dpi=130)
    plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot hyperparameter sweep figures.")
    parser.add_argument("--summary-csv", type=Path, default=Path("docs/sweep_summary.csv"))
    parser.add_argument("--figures-dir", type=Path, default=Path("docs/figures"))
    args = parser.parse_args()
    plot_sweep_results(args.summary_csv, args.figures_dir)
    print(f"Saved sweep figures to {args.figures_dir}")
