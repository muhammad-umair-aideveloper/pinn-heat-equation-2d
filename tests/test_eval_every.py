"""Unit tests for periodic eval_every logging in history.csv."""

import csv
from pathlib import Path

from src.config import PINNConfig
from src.train import train_pinn


def test_eval_every_zero_unchanged_columns(tmp_path: Path) -> None:
    """eval_every=0 keeps default history.csv columns without rel_l2_pct."""
    cfg = PINNConfig(
        epochs=3,
        hidden_dim=8,
        num_hidden_layers=2,
        n_collocation_pde=16,
        n_collocation_ic=8,
        n_collocation_bc=8,
        log_frequency=1,
        eval_every=0,
        results_dir=tmp_path,
        model_path=tmp_path / "pinn.pt",
        loss_curve_path=tmp_path / "loss_curve.png",
        metrics_path=tmp_path / "metrics.md",
        gif_path=tmp_path / "heat.gif",
    )
    train_pinn(cfg)
    with open(tmp_path / "history.csv", "r", encoding="utf-8") as f:
        header = next(csv.reader(f))
    assert header == ["epoch", "loss_total", "loss_pde", "loss_ic", "loss_bc"]


def test_eval_every_positive_adds_rel_l2_column(tmp_path: Path) -> None:
    """eval_every>0 adds rel_l2_pct column to history.csv."""
    cfg = PINNConfig(
        epochs=3,
        hidden_dim=8,
        num_hidden_layers=2,
        n_collocation_pde=16,
        n_collocation_ic=8,
        n_collocation_bc=8,
        log_frequency=1,
        eval_every=2,
        results_dir=tmp_path,
        model_path=tmp_path / "pinn.pt",
        loss_curve_path=tmp_path / "loss_curve.png",
        metrics_path=tmp_path / "metrics.md",
        gif_path=tmp_path / "heat.gif",
    )
    train_pinn(cfg)
    with open(tmp_path / "history.csv", "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = list(reader)
    assert "rel_l2_pct" in header
    assert len(rows) >= 2
