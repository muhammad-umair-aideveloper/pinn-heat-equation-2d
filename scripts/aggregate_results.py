"""Aggregate metrics.json across ablation runs into results/summary.csv."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np


def _read_runs(input_root: Path) -> Dict[str, List[Dict[str, Any]]]:
    """Load metrics from run directories grouped by method."""
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for run_dir in sorted(input_root.iterdir()):
        if not run_dir.is_dir():
            continue
        metrics_file = run_dir / "metrics.json"
        if not metrics_file.exists():
            continue
        name = run_dir.name
        method = name.rsplit("_seed", 1)[0] if "_seed" in name else name
        with open(metrics_file, "r", encoding="utf-8") as f:
            metrics = json.load(f)
        if "seed" not in metrics and "_seed" in name:
            metrics["seed"] = int(name.rsplit("_seed", 1)[1])
        grouped[method].append(metrics)
    return grouped


def _summarize(method: str, items: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute mean and standard deviation for one method's completed runs."""
    l2s = [float(x["mean_rel_l2_pct"]) for x in items]
    max_errs = [float(x["max_abs_error"]) for x in items]
    times = [float(x["training_time_seconds"]) for x in items]
    params = int(items[0].get("num_parameters", 0))
    return {
        "method": method,
        "n_seeds": len(items),
        "rel_l2_mean_pct": float(np.mean(l2s)),
        "rel_l2_std_pct": float(np.std(l2s)),
        "max_abs_error_mean": float(np.mean(max_errs)),
        "max_abs_error_std": float(np.std(max_errs)),
        "train_time_mean_s": float(np.mean(times)),
        "train_time_std_s": float(np.std(times)),
        "num_parameters": params,
    }


def _write_rows(rows: List[Dict[str, Any]], output_csv: Path) -> None:
    """Write summary rows, preserving their field order."""
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def aggregate_runs(input_root: Path, output_csv: Path) -> List[Dict[str, Any]]:
    """Aggregate metrics.json from <method>_seed<seed> subdirectories into a CSV."""
    grouped = _read_runs(input_root)
    rows: List[Dict[str, Any]] = []
    for method, items in grouped.items():
        rows.append(_summarize(method, items))
    _write_rows(rows, output_csv)
    return rows


def aggregate_day9_runs(
    input_root: Path, output_dir: Path
) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Write matched hard-constraint and separate problem-variant result tables."""
    grouped = _read_runs(input_root)
    baseline_keys = {
        (int(item["seed"]), int(item["epochs"]))
        for item in grouped.get("baseline", [])
        if "seed" in item and "epochs" in item
    }
    hard_keys = {
        (int(item["seed"]), int(item["epochs"]))
        for item in grouped.get("hard_constraints", [])
        if "seed" in item and "epochs" in item
    }
    matched_keys = baseline_keys & hard_keys

    paired_rows: List[Dict[str, Any]] = []
    for method in ("baseline", "hard_constraints"):
        matching = [
            item
            for item in grouped.get(method, [])
            if "seed" in item
            and "epochs" in item
            and (int(item["seed"]), int(item["epochs"])) in matched_keys
        ]
        if matching:
            row = _summarize(method, matching)
            row["matched_epochs"] = ", ".join(
                str(epoch) for epoch in sorted({int(item["epochs"]) for item in matching})
            )
            row["matched_seeds"] = ", ".join(
                str(seed) for seed in sorted({int(item["seed"]) for item in matching})
            )
            paired_rows.append(row)

    variant_rows: List[Dict[str, Any]] = []
    reference_names = {
        "source_term": "manufactured_forced_solution",
        "multimode_ic": "multi_mode_heat_solution",
    }
    for method, reference in reference_names.items():
        items = grouped.get(method, [])
        if items:
            row = _summarize(method, items)
            row["reference_solution"] = reference
            variant_rows.append(row)

    _write_rows(paired_rows, output_dir / "day9_hard_constraints.csv")
    _write_rows(variant_rows, output_dir / "day9_problem_variants.csv")
    return paired_rows, variant_rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Aggregate ablation metrics.json files.")
    parser.add_argument("--input-root", type=Path, default=Path("results/ablations"))
    parser.add_argument("--output-csv", type=Path, default=Path("results/summary.csv"))
    parser.add_argument("--day9", action="store_true", help="Write Day 9 comparison tables")
    args = parser.parse_args()
    summary = aggregate_runs(args.input_root, args.output_csv)
    print(f"Aggregated {len(summary)} methods into {args.output_csv}")
    if args.day9:
        paired, variants = aggregate_day9_runs(args.input_root, args.output_csv.parent)
        print(f"Day 9 tables: {len(paired)} matched methods, {len(variants)} variants")
