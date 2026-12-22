"""Plot relative L2 convergence vs epoch across runs on a log-y scale."""

import argparse
import csv
from pathlib import Path
from typing import List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_convergence(run_dirs: List[Path], save_path: Path) -> None:
    """Plot rel_l2_pct vs epoch from history.csv for each run directory."""
    plt.figure(figsize=(8, 5), dpi=130)
    plotted = 0
    for run_dir in run_dirs:
        csv_path = run_dir / "history.csv"
        if not csv_path.exists():
            continue
        epochs: List[float] = []
        l2_vals: List[float] = []
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames is None or "rel_l2_pct" not in reader.fieldnames:
                continue
            for row in reader:
                raw = row.get("rel_l2_pct", "").strip()
                if not raw or raw.lower() == "nan":
                    continue
                epochs.append(float(row["epoch"]))
                l2_vals.append(float(raw))
        if epochs:
            plt.semilogy(epochs, l2_vals, marker="o", markersize=3, label=run_dir.name)
            plotted += 1

    plt.xlabel("Epoch")
    plt.ylabel("Relative L2 Error (%) [log scale]")
    plt.title("Convergence: Relative L2 Error vs Epoch")
    plt.grid(True, which="both", linestyle="--", alpha=0.5)
    if plotted > 0:
        plt.legend(fontsize=9)
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=130)
    plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot relative L2 convergence curves.")
    parser.add_argument("--run-dirs", type=Path, nargs="+", required=True)
    parser.add_argument(
        "--output", type=Path, default=Path("docs/figures/convergence_rel_l2.png")
    )
    args = parser.parse_args()
    plot_convergence(args.run_dirs, args.output)
    print(f"Saved convergence plot to {args.output}")
