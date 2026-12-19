"""Unit tests for hyperparameter sweep config generation and resume behavior."""

import json
from pathlib import Path

from scripts.run_sweep import build_sweep_runs, run_sweep
from src.config import load_config


def test_build_sweep_runs_deduplicates_default() -> None:
    """Verify full one-at-a-time sweep has 11 unique runs and 1 shared default."""
    base = load_config(Path("configs/default.yaml"))
    runs = build_sweep_runs(base)
    tags = [r[0] for r in runs]
    assert tags.count("default") == 1
    assert len(runs) == 11  # 1 default + 2*5 non-default values


def test_run_sweep_resume_skips_finished(monkeypatch, tmp_path: Path) -> None:
    """Verify run_sweep skips runs that already have metrics.json."""
    done_dir = tmp_path / "sweep" / "default_seed0"
    done_dir.mkdir(parents=True)
    (done_dir / "metrics.json").write_text(json.dumps({"mean_rel_l2_pct": 1.0}), encoding="utf-8")

    called: list[str] = []

    def fake_run(cmd, **kwargs):
        called.append(" ".join(cmd))
        class Res:
            returncode = 0
        return Res()

    monkeypatch.setattr("scripts.run_sweep.subprocess.run", fake_run)
    run_sweep(
        seeds=[0],
        epochs=1,
        only="width",
        output_root=tmp_path / "sweep",
        progress_file=tmp_path / "progress.txt",
    )
    # width has 3 values: 32, 64 (default -> skipped), 128 -> 2 runs * 2 subprocess calls = 4 calls
    assert len(called) == 4
