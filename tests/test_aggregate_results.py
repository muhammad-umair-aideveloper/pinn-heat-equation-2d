"""Unit tests for scripts/aggregate_results.py."""

import csv
import json
from pathlib import Path

from scripts.aggregate_results import aggregate_runs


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
