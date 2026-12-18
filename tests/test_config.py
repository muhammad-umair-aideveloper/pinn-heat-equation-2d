"""Unit tests for YAML config loading, saving, and CLI overrides."""

from pathlib import Path

import pytest

from src.config import (
    InitialConditionConfig,
    ModeConfig,
    PINNConfig,
    ProblemConfig,
    load_config,
    save_config,
)
from src.train import build_config_from_args, parse_args


def test_load_default_yaml() -> None:
    """Verify configs/default.yaml loads cleanly into PINNConfig."""
    cfg = load_config(Path("configs/default.yaml"))
    assert cfg.alpha == 0.01
    assert cfg.epochs == 5000
    assert cfg.hidden_dim == 64
    assert cfg.num_hidden_layers == 4
    assert cfg.seed == 42
    assert cfg.sampling.adaptive.enabled is False
    assert cfg.model.hard_constraints.enabled is False
    assert cfg.problem.source.enabled is False
    assert [(mode.m, mode.n, mode.amplitude) for mode in cfg.problem.ic.modes] == [
        (1, 1, 1.0)
    ]


def test_all_yaml_configs_load() -> None:
    """Verify every default and experiment YAML builds a valid configuration."""
    config_paths = sorted(Path("configs").rglob("*.yaml"))
    assert config_paths

    for config_path in config_paths:
        load_config(config_path)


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


def test_load_day9_nested_problem_options(tmp_path: Path) -> None:
    """Verify nested Day 9 switches and multiple modes load from YAML."""
    config_path = tmp_path / "day9.yaml"
    config_path.write_text(
        "model:\n  hard_constraints:\n    enabled: true\n"
        "problem:\n  source:\n    enabled: true\n  ic:\n    modes:\n"
        "      - {m: 1, n: 1, amplitude: 0.75}\n"
        "      - {m: 2, n: 3, amplitude: -0.25}\n",
        encoding="utf-8",
    )
    config = load_config(config_path)
    assert config.model.hard_constraints.enabled
    assert config.problem.source.enabled
    assert [(mode.m, mode.n, mode.amplitude) for mode in config.problem.ic.modes] == [
        (1, 1, 0.75),
        (2, 3, -0.25),
    ]


def test_invalid_initial_mode_is_rejected() -> None:
    """Reject invalid spatial mode numbers."""
    with pytest.raises(ValueError, match="mode numbers"):
        PINNConfig(problem=ProblemConfig(ic=InitialConditionConfig(modes=[ModeConfig(m=0)])))


def test_loaded_invalid_config_is_rejected(tmp_path: Path) -> None:
    """Verify invalid YAML values fail while loading configuration."""
    config_path = tmp_path / "invalid.yaml"
    config_path.write_text("epochs: -1\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_config(config_path)


def test_nested_adaptive_sampling_config_round_trip(tmp_path: Path) -> None:
    """Verify nested adaptive sampling settings survive YAML serialization."""
    config_path = tmp_path / "adaptive.yaml"
    config_path.write_text(
        "sampling:\n"
        "  adaptive:\n"
        "    enabled: true\n"
        "    period: 5\n"
        "    num_candidates: 20\n"
        "    num_add: 3\n"
        "    max_points: 9\n",
        encoding="utf-8",
    )
    config = load_config(config_path)
    assert config.sampling.adaptive.enabled
    assert config.sampling.adaptive.period == 5
    assert config.sampling.adaptive.num_candidates == 20
    assert config.sampling.adaptive.num_add == 3
    assert config.sampling.adaptive.max_points == 9

    save_config(config, tmp_path / "saved.yaml")
    assert load_config(tmp_path / "saved.yaml").sampling == config.sampling


@pytest.mark.parametrize(
    "sampling_yaml",
    [
        "sampling: []\n",
        "sampling:\n  adaptive: []\n",
        "sampling:\n  adaptive:\n    period: 0\n",
        "sampling:\n  adaptive:\n    num_candidates: 2\n    num_add: 3\n",
    ],
)
def test_invalid_adaptive_sampling_config_is_rejected(
    tmp_path: Path, sampling_yaml: str
) -> None:
    """Verify malformed or unsafe adaptive sampling settings are rejected."""
    config_path = tmp_path / "invalid_sampling.yaml"
    config_path.write_text(sampling_yaml, encoding="utf-8")
    with pytest.raises((TypeError, ValueError)):
        load_config(config_path)
