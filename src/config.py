"""Configuration module for 2D Heat Equation PINN.

Defines all physics constants, neural network hyperparameters, training settings,
and filesystem paths. Centralizing these prevents hardcoded magic numbers.
"""

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml


@dataclass
class AdaptiveSamplingConfig:
    """Controls periodic residual-based adaptive collocation sampling."""

    enabled: bool = False
    period: int = 100
    num_candidates: int = 2000
    num_add: int = 100
    max_points: int = 1000

    def validate(self) -> None:
        """Validate adaptive sampling cadence, pool size, and retained point limits."""
        if self.period <= 0 or self.num_candidates <= 0 or self.num_add <= 0:
            raise ValueError("adaptive sampling period and point counts must be positive")
        if self.num_add > self.num_candidates:
            raise ValueError("num_add cannot exceed num_candidates")
        if self.max_points <= 0:
            raise ValueError("adaptive sampling max_points must be positive")


@dataclass
class SamplingConfig:
    """Groups collocation sampling strategies under one config section."""

    adaptive: AdaptiveSamplingConfig = field(default_factory=AdaptiveSamplingConfig)


@dataclass
class ModeConfig:
    """One separable sine mode and its initial-condition amplitude."""

    m: int = 1
    n: int = 1
    amplitude: float = 1.0

    def validate(self) -> None:
        """Validate positive spatial mode numbers and a finite amplitude."""
        if self.m <= 0 or self.n <= 0:
            raise ValueError("initial-condition mode numbers must be positive")
        if not isinstance(self.amplitude, (int, float)):
            raise ValueError("initial-condition mode amplitude must be numeric")


@dataclass
class InitialConditionConfig:
    """Defines the sine modes composing the initial temperature field."""

    modes: List[ModeConfig] = field(default_factory=lambda: [ModeConfig()])

    def validate(self) -> None:
        """Validate all configured initial-condition modes."""
        if not self.modes:
            raise ValueError("at least one initial-condition mode is required")
        for mode in self.modes:
            if not isinstance(mode, ModeConfig):
                raise ValueError("initial-condition modes must be ModeConfig instances")
            mode.validate()


@dataclass
class SourceConfig:
    """Controls the optional manufactured forcing term."""

    enabled: bool = False


@dataclass
class ProblemConfig:
    """Groups source, boundary-condition, and initial-condition variants."""

    bc_type: str = "dirichlet"  # dirichlet | neumann
    source: SourceConfig = field(default_factory=SourceConfig)
    ic: InitialConditionConfig = field(default_factory=InitialConditionConfig)


@dataclass
class HardConstraintsConfig:
    """Controls analytical enforcement of the initial and boundary conditions."""

    enabled: bool = False


@dataclass
class ModelOptionsConfig:
    """Groups optional neural-network output transforms."""

    hard_constraints: HardConstraintsConfig = field(default_factory=HardConstraintsConfig)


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
    activation: str = "tanh"  # tanh | silu | sin
    fourier_features_enabled: bool = False
    fourier_num_features: int = 64
    fourier_sigma: float = 1.0
    model: ModelOptionsConfig = field(default_factory=ModelOptionsConfig)
    problem: ProblemConfig = field(default_factory=ProblemConfig)

    # Sampling per epoch
    n_collocation_pde: int = 5000  # Resampled interior points
    n_collocation_ic: int = 1000  # Initial condition points at t=0
    n_collocation_bc: int = 1000  # Boundary points across all 4 edges
    sampling: SamplingConfig = field(default_factory=SamplingConfig)

    # Training parameters
    epochs: int = 5000
    learning_rate: float = 1e-3
    scheduler: str = "none"  # none | cosine | step | exponential
    lbfgs_enabled: bool = False
    lbfgs_max_iter: int = 500
    lbfgs_lr: float = 1.0
    log_frequency: int = 100
    eval_every: int = 0  # 0 = disabled; >0 evaluates relative L2 every N epochs
    seed: int = 42
    device: str = "auto"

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

    def __post_init__(self) -> None:
        """Validate configuration values that are unsafe or ambiguous."""
        self.validate()

    def validate(self) -> None:
        """Raise ValueError when a configuration field cannot be used safely.

        Raises:
            ValueError: If physics, architecture, sampling, or training values are invalid.
        """
        if self.alpha <= 0.0:
            raise ValueError("alpha must be positive")
        if self.x_min >= self.x_max or self.y_min >= self.y_max or self.t_min >= self.t_max:
            raise ValueError("domain minimum bounds must be smaller than maximum bounds")
        if self.hidden_dim <= 0 or self.num_hidden_layers <= 0:
            raise ValueError("hidden_dim and num_hidden_layers must be positive")
        if self.input_dim != 3 or self.output_dim != 1:
            raise ValueError("PINN input_dim must be 3 and output_dim must be 1")
        if self.n_collocation_pde <= 0 or self.n_collocation_ic <= 0:
            raise ValueError("PDE and initial-condition sample counts must be positive")
        if self.n_collocation_bc <= 0 or self.n_collocation_bc % 4 != 0:
            raise ValueError("n_collocation_bc must be positive and divisible by 4")
        if self.epochs <= 0 or self.log_frequency <= 0:
            raise ValueError("epochs and log_frequency must be positive")
        if self.learning_rate <= 0.0:
            raise ValueError("learning_rate must be positive")
        if self.weight_pde < 0.0 or self.weight_ic < 0.0 or self.weight_bc < 0.0:
            raise ValueError("loss weights must be non-negative")
        if self.eval_grid_size <= 0:
            raise ValueError("eval_grid_size must be positive")
        if any(time < self.t_min or time > self.t_max for time in self.eval_times):
            raise ValueError("eval_times must lie within the temporal domain")
        if self.scheduler.lower() not in {"none", "cosine", "step", "exponential"}:
            raise ValueError("scheduler must be none, cosine, step, or exponential")
        if not isinstance(self.sampling, SamplingConfig):
            raise ValueError("sampling must be a SamplingConfig instance")
        if not isinstance(self.sampling.adaptive, AdaptiveSamplingConfig):
            raise ValueError("sampling.adaptive must be an AdaptiveSamplingConfig instance")
        self.sampling.adaptive.validate()
        if not isinstance(self.model, ModelOptionsConfig):
            raise ValueError("model must be a ModelOptionsConfig instance")
        if not isinstance(self.model.hard_constraints, HardConstraintsConfig):
            raise ValueError("model.hard_constraints must be a HardConstraintsConfig instance")
        if not isinstance(self.problem, ProblemConfig):
            raise ValueError("problem must be a ProblemConfig instance")
        if not isinstance(self.problem.source, SourceConfig):
            raise ValueError("problem.source must be a SourceConfig instance")
        if not isinstance(self.problem.ic, InitialConditionConfig):
            raise ValueError("problem.ic must be an InitialConditionConfig instance")
        self.problem.ic.validate()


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
    if "sampling" in data:
        sampling_data = data["sampling"]
        if not isinstance(sampling_data, dict):
            raise ValueError("sampling configuration must be a mapping")
        adaptive_data = sampling_data.get("adaptive", {})
        if not isinstance(adaptive_data, dict):
            raise ValueError("sampling.adaptive configuration must be a mapping")
        data["sampling"] = SamplingConfig(
            adaptive=AdaptiveSamplingConfig(**adaptive_data)
        )
    if "model" in data:
        model_data = data["model"]
        if not isinstance(model_data, dict):
            raise ValueError("model configuration must be a mapping")
        hard_data = model_data.get("hard_constraints", {})
        if not isinstance(hard_data, dict):
            raise ValueError("model.hard_constraints configuration must be a mapping")
        data["model"] = ModelOptionsConfig(
            hard_constraints=HardConstraintsConfig(**hard_data)
        )
    if "problem" in data:
        problem_data = data["problem"]
        if not isinstance(problem_data, dict):
            raise ValueError("problem configuration must be a mapping")
        source_data = problem_data.get("source", {})
        ic_data = problem_data.get("ic", {})
        if not isinstance(source_data, dict) or not isinstance(ic_data, dict):
            raise ValueError("problem.source and problem.ic configurations must be mappings")
        modes_data = ic_data.get("modes", [{"m": 1, "n": 1, "amplitude": 1.0}])
        if not isinstance(modes_data, list):
            raise ValueError("problem.ic.modes must be a list")
        try:
            modes = [
                ModeConfig(**mode) if isinstance(mode, dict) else ModeConfig(*mode)
                for mode in modes_data
            ]
        except (TypeError, ValueError) as error:
            message = "each problem.ic.modes entry must define m, n, and amplitude"
            raise ValueError(message) from error
        data["problem"] = ProblemConfig(
            source=SourceConfig(**source_data),
            ic=InitialConditionConfig(modes=modes),
        )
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
