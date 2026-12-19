"""Aggregate metrics.json across hyperparameter sweep runs into sweep_summary.csv."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np


def aggregate_sweep(input_root: Path, output_csv: Path) -> List[Dict[str, Any]]:
    """Aggregate metrics.json from <setting>_seed<seed> subdirectories."""
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for run_dir in sorted(input_root.iterdir()):
        if not run_dir.is_dir():
            continue
        metrics_file = run_dir / "metrics.json"
        if not metrics_file.exists():
            continue
        name = run_dir.name
        setting = name.rsplit("_seed", 1)[0] if "_seed" in name else name
        with open(metrics_file, "r", encoding="utf-8") as f:
            grouped[setting].append(json.load(f))

    rows: List[Dict[str, Any]] = []
    for setting, items in grouped.items():
        l2s = [float(x["mean_rel_l2_pct"]) for x in items]
        max_errs = [float(x["max_abs_error"]) for x in items]
        times = [float(x["training_time_seconds"]) for x in items]
        params = int(items[0].get("num_parameters", 0))
        rows.append(
            {
                "setting": setting,
                "n_seeds": len(items),
                "rel_l2_mean_pct": float(np.mean(l2s)),
                "rel_l2_std_pct": float(np.std(l2s)),
                "max_abs_error_mean": float(np.mean(max_errs)),
                "max_abs_error_std": float(np.std(max_errs)),
                "train_time_mean_s": float(np.mean(times)),
                "train_time_std_s": float(np.std(times)),
                "num_parameters": params,
            }
        )

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "setting",
        "n_seeds",
        "rel_l2_mean_pct",
        "rel_l2_std_pct",
        "max_abs_error_mean",
        "max_abs_error_std",
        "train_time_mean_s",
        "train_time_std_s",
        "num_parameters",
    ]
    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Aggregate hyperparameter sweep results.")
    parser.add_argument("--input-root", type=Path, default=Path("results/sweep"))
    parser.add_argument("--output-csv", type=Path, default=Path("docs/sweep_summary.csv"))
    args = parser.parse_args()
    summary = aggregate_sweep(args.input_root, args.output_csv)
    print(f"Aggregated {len(summary)} sweep settings into {args.output_csv}")
