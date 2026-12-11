"""Configuration module for 2D Heat Equation PINN.

Defines all physics constants, neural network hyperparameters, training settings,
and filesystem paths. Centralizing these prevents hardcoded magic numbers.
"""

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml


@dataclass
class PINNConfig:
    """Hyperparameters and configuration settings for PINN training and evaluation."""

    # Physics parameters
    alpha: float = 0.01  # Thermal diffusivity coefficient (m^2/s)
    x_min: float = 0.0
    x_max: float = 1.0
    y_min: float = 0.0
    y_max: float = 1.0
    t_min: float = 0.0
    t_max: float = 1.0

    # Architecture
    input_dim: int = 3  # (x, y, t)
    hidden_dim: int = 64
    num_hidden_layers: int = 4
    output_dim: int = 1  # T(x, y, t)
    fourier_features_enabled: bool = False
    fourier_num_features: int = 64
    fourier_sigma: float = 1.0

    # Sampling per epoch
    n_collocation_pde: int = 5000  # Resampled interior points
    n_collocation_ic: int = 1000  # Initial condition points at t=0
    n_collocation_bc: int = 1000  # Boundary points across all 4 edges

    # Training parameters
    epochs: int = 5000
    learning_rate: float = 1e-3
    scheduler: str = "none"  # none | cosine | step | exponential
    log_frequency: int = 100
    seed: int = 42
    device: str = "cpu"

    # Loss term weights (weighted sum in total loss)
    weight_pde: float = 1.0
    weight_ic: float = 20.0
    weight_bc: float = 20.0
    adaptive_loss_enabled: bool = False
    adaptive_loss_update_freq: int = 100
    adaptive_loss_ema: float = 0.9

    # Evaluation settings
    eval_grid_size: int = 50  # 50x50 spatial grid
    eval_times: List[float] = field(default_factory=lambda: [0.0, 0.25, 0.5, 1.0])

    # Visualization settings
    gif_frames: int = 40
    gif_fps: int = 10

    # File paths (relative to repository root)
    results_dir: Path = Path("results")
    model_path: Path = Path("results/pinn.pt")
    loss_curve_path: Path = Path("results/loss_curve.png")
    metrics_path: Path = Path("results/metrics.md")
    gif_path: Path = Path("results/heat_evolution.gif")


def load_config(config_path: Optional[Path] = None) -> PINNConfig:
    """Load PINNConfig from a YAML file, falling back to defaults.

    Args:
        config_path: Optional path to a YAML configuration file.

    Returns:
        Populated PINNConfig instance.
    """
    if config_path is None:
        return PINNConfig()
    with open(config_path, "r", encoding="utf-8") as f:
        data: Dict[str, Any] = yaml.safe_load(f) or {}
    path_fields = {"results_dir", "model_path", "loss_curve_path", "metrics_path", "gif_path"}
    for key in path_fields:
        if key in data and data[key] is not None:
            data[key] = Path(data[key])
    return PINNConfig(**data)


def save_config(config: PINNConfig, save_path: Path) -> None:
    """Save a PINNConfig instance to a YAML file.

    Args:
        config: PINNConfig instance to serialize.
        save_path: Destination YAML file path.
    """
    save_path.parent.mkdir(parents=True, exist_ok=True)
    data = asdict(config)
    for key, val in data.items():
        if isinstance(val, Path):
            data[key] = str(val)
    with open(save_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False)
