"""Unit tests for scripts/run_queue.py."""

import json
import time
from pathlib import Path

from scripts.run_queue import build_queue_items, run_queue


def test_queue_builds_pending_list_and_skips_finished(tmp_path: Path) -> None:
    """Verify build_queue_items orders groups and skips runs with metrics.json."""
    items = build_queue_items(seeds=[0], only="sweep", output_root=tmp_path)
    assert len(items) == 11
    assert items[0]["group"] == "sweep"

    # Mark first item finished
    first_dir: Path = items[0]["run_dir"]
    first_dir.mkdir(parents=True)
    (first_dir / "metrics.json").write_text(json.dumps({"mean_rel_l2_pct": 1.0}), encoding="utf-8")

    items_after = build_queue_items(seeds=[0], only="sweep", output_root=tmp_path)
    assert len(items_after) == 10


def test_queue_respects_max_minutes(monkeypatch, tmp_path: Path) -> None:
    """Verify run_queue stops gracefully when --max-minutes budget is reached."""
    called = 0

    def fake_run(*args, **kwargs):
        nonlocal called
        called += 1
        time.sleep(0.05)

        class Res:
            returncode = 0

        return Res()

    monkeypatch.setattr("scripts.run_queue.subprocess.run", fake_run)
    total, completed = run_queue(
        epochs=1,
        seeds=[0],
        max_minutes=0.0005,  # ~0.03s -> stops after first run
        only="sweep",
        output_root=tmp_path / "q",
        progress_file=tmp_path / "progress.txt",
    )
    assert total == 11
    assert completed == 1
    assert called == 2  # 1 train + 1 evaluate
