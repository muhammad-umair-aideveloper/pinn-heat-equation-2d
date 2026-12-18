"""Unit tests for scripts/aggregate_results.py."""

import csv
import json
from pathlib import Path

from scripts.aggregate_results import aggregate_day9_runs, aggregate_runs


def test_aggregate_runs_with_fake_metrics(tmp_path: Path) -> None:
    """Verify aggregate_runs computes mean and std across seeds into CSV."""
    root = tmp_path / "ablations"
    for seed, l2, err, t in [(0, 1.0, 0.02, 10.0), (1, 3.0, 0.04, 14.0)]:
        d = root / f"baseline_seed{seed}"
        d.mkdir(parents=True)
        with open(d / "metrics.json", "w", encoding="utf-8") as f:
            json.dump(
                {
                    "mean_rel_l2_pct": l2,
                    "max_abs_error": err,
                    "training_time_seconds": t,
                    "num_parameters": 12801,
                },
                f,
            )

    out_csv = tmp_path / "summary.csv"
    rows = aggregate_runs(root, out_csv)
    assert len(rows) == 1
    assert rows[0]["method"] == "baseline"
    assert rows[0]["n_seeds"] == 2
    assert abs(rows[0]["rel_l2_mean_pct"] - 2.0) < 1e-9
    assert abs(rows[0]["rel_l2_std_pct"] - 1.0) < 1e-9
    assert out_csv.exists()
    with open(out_csv, "r", encoding="utf-8") as f:
        parsed = list(csv.DictReader(f))
    assert len(parsed) == 1


def test_day9_aggregation_matches_runs_and_separates_references(tmp_path: Path) -> None:
    """Pair baseline/hard runs by seed and epochs; keep other references separate."""
    root = tmp_path / "ablations"
    metrics = {
        "mean_rel_l2_pct": 1.0,
        "max_abs_error": 0.1,
        "training_time_seconds": 3.0,
        "num_parameters": 8,
        "epochs": 3,
    }
    for method, seed, error in (
        ("baseline", 0, 1.0),
        ("baseline", 1, 2.0),
        ("hard_constraints", 0, 1.5),
        ("source_term", 0, 3.0),
        ("multimode_ic", 0, 4.0),
    ):
        run_dir = root / f"{method}_seed{seed}"
        run_dir.mkdir(parents=True)
        run_metrics = {**metrics, "seed": seed, "mean_rel_l2_pct": error}
        (run_dir / "metrics.json").write_text(json.dumps(run_metrics), encoding="utf-8")

    paired, variants = aggregate_day9_runs(root, tmp_path / "tables")
    assert [row["method"] for row in paired] == ["baseline", "hard_constraints"]
    assert all(row["n_seeds"] == 1 for row in paired)
    assert all(row["matched_seeds"] == "0" for row in paired)
    assert [row["method"] for row in variants] == ["source_term", "multimode_ic"]
    assert variants[0]["reference_solution"] == "manufactured_forced_solution"
    assert variants[1]["reference_solution"] == "multi_mode_heat_solution"
