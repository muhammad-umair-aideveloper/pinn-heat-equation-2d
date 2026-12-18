"""Tests for safe, resumable ablation experiment execution."""

import subprocess
from pathlib import Path
from typing import List

import pytest

from scripts import run_experiments


def test_runner_skips_metrics_and_continues_after_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verify completed runs are skipped and later runs survive a failed subprocess."""
    output_root = tmp_path / "ablations"
    completed_dir = output_root / "baseline_seed1"
    completed_dir.mkdir(parents=True)
    (completed_dir / "metrics.json").write_text(
        '{"seed": 1, "epochs": 5000, "n_collocation_pde": 5000, '
        '"mean_rel_l2_pct": 1.0, "max_abs_error": 0.1}',
        encoding="utf-8",
    )
    calls: List[List[str]] = []

    def fake_run(command: List[str], **kwargs: object) -> None:
        calls.append(command)
        if "baseline.yaml" in command[-1]:
            raise subprocess.CalledProcessError(returncode=1, cmd=command)
        if "src/evaluate.py" in command:
            run_dir = Path(command[command.index("--run-dir") + 1])
            (run_dir / "metrics.json").write_text("{}", encoding="utf-8")

    monkeypatch.setattr(run_experiments.subprocess, "run", fake_run)

    run_experiments.run_all_experiments(
        seeds=[1, 2],
        output_root=output_root,
        methods=["baseline", "fourier"],
    )

    assert len(calls) == 5
    assert sum("src/evaluate.py" in command for command in calls) == 2
    assert (tmp_path / "progress.txt").read_text(encoding="utf-8").splitlines() == [
        "SKIP baseline seed=1: matching metrics.json exists",
        "FAIL baseline seed=2: exit=1; see "
        f"{output_root / 'baseline_seed2' / 'run.log'}",
        f"DONE fourier seed=1: {output_root / 'fourier_seed1'}",
        f"DONE fourier seed=2: {output_root / 'fourier_seed2'}",
    ]


def test_runner_rejects_unknown_methods(tmp_path: Path) -> None:
    """Verify invalid method names fail before any experiment starts."""
    with pytest.raises(ValueError, match="Unknown experiment methods"):
        run_experiments.run_all_experiments(
            seeds=[0], output_root=tmp_path / "ablations", methods=["unknown"]
        )


def test_runner_registers_day9_experiments() -> None:
    """Verify all Day 9 presets are available to resumable runs."""
    assert {"hard_constraints", "source_term", "multimode_ic"}.issubset(
        run_experiments.METHODS
    )
    for method in ("hard_constraints", "source_term", "multimode_ic"):
        assert (Path("configs/experiments") / f"{method}.yaml").is_file()


def test_runner_retrains_when_completed_metrics_do_not_match(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Do not resume a result with a different epoch count or collocation size."""
    run_dir = tmp_path / "ablations" / "baseline_seed0"
    run_dir.mkdir(parents=True)
    (run_dir / "metrics.json").write_text(
        '{"seed": 0, "epochs": 1, "n_collocation_pde": 8}',
        encoding="utf-8",
    )
    calls: List[List[str]] = []

    def fake_run(command: List[str], **kwargs: object) -> None:
        calls.append(command)

    monkeypatch.setattr(run_experiments.subprocess, "run", fake_run)
    run_experiments.run_all_experiments(
        seeds=[0],
        epochs=3,
        n_pde=16,
        output_root=tmp_path / "ablations",
        methods=["baseline"],
    )

    assert len(calls) == 2
    assert "--epochs" in calls[0][-1]
    assert "--n-pde" in calls[0][-1]


def test_runner_retrains_when_evaluation_metrics_are_missing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Treat matching training-only metrics as incomplete until evaluation finishes."""
    run_dir = tmp_path / "ablations" / "baseline_seed0"
    run_dir.mkdir(parents=True)
    (run_dir / "metrics.json").write_text(
        '{"seed": 0, "epochs": 5000, "n_collocation_pde": 5000}',
        encoding="utf-8",
    )
    calls: List[List[str]] = []

    def fake_run(command: List[str], **kwargs: object) -> None:
        calls.append(command)

    monkeypatch.setattr(run_experiments.subprocess, "run", fake_run)
    run_experiments.run_all_experiments(
        seeds=[0],
        output_root=tmp_path / "ablations",
        methods=["baseline"],
    )
    assert len(calls) == 2
