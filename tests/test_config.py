"""Unit tests for YAML config loading, saving, and CLI overrides."""

from pathlib import Path

import pytest

from src.config import PINNConfig, load_config, save_config
from src.train import build_config_from_args, parse_args


def test_load_default_yaml() -> None:
    """Verify configs/default.yaml loads cleanly into PINNConfig."""
    cfg = load_config(Path("configs/default.yaml"))
    assert cfg.alpha == 0.01
    assert cfg.epochs == 5000
    assert cfg.hidden_dim == 64
    assert cfg.num_hidden_layers == 4
    assert cfg.seed == 42


def test_save_and_reload_config(tmp_path: Path) -> None:
    """Verify saving and reloading PINNConfig preserves values."""
    cfg = PINNConfig(epochs=123, learning_rate=5e-4, seed=7)
    out = tmp_path / "cfg.yaml"
    save_config(cfg, out)
    reloaded = load_config(out)
    assert reloaded.epochs == 123
    assert reloaded.learning_rate == 5e-4
    assert reloaded.seed == 7


def test_cli_overrides_and_run_dir(monkeypatch, tmp_path: Path) -> None:
    """Verify CLI flags override YAML config and resolve_run_dir creates versioned path."""
    monkeypatch.setattr(
        "sys.argv",
        [
            "train.py",
            "--config",
            "configs/default.yaml",
            "--epochs",
            "50",
            "--lr",
            "0.002",
            "--seed",
            "99",
            "--run-name",
            "test_run",
        ],
    )
    args = parse_args()
    cfg = build_config_from_args(args)
    assert cfg.epochs == 50
    assert cfg.learning_rate == 0.002
    assert cfg.seed == 99
    assert "test_run" in str(cfg.results_dir)
    if cfg.results_dir.exists() and "test_run" in str(cfg.results_dir):
        cfg.results_dir.rmdir()


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("alpha", 0.0),
        ("epochs", 0),
        ("learning_rate", -1e-3),
        ("n_collocation_bc", 15),
        ("weight_pde", -1.0),
        ("eval_grid_size", 0),
    ],
)
def test_invalid_config_values_raise(field: str, value: object) -> None:
    """Verify unsafe configuration values are rejected."""
    with pytest.raises(ValueError):
        PINNConfig(**{field: value})


def test_loaded_invalid_config_is_rejected(tmp_path: Path) -> None:
    """Verify invalid YAML values fail while loading configuration."""
    config_path = tmp_path / "invalid.yaml"
    config_path.write_text("epochs: -1\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_config(config_path)
