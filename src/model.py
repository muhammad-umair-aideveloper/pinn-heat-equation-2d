"""Physics-Informed Neural Network (PINN) architecture for 2D Heat Equation.

Defines a Multi-Layer Perceptron (MLP) taking spatio-temporal coordinates (x, y, t)
and predicting temperature T(x, y, t).
"""

import torch
import torch.nn as nn

from src.config import PINNConfig
from src.fourier_features import RandomFourierFeatures
from src.solutions import initial_condition_torch


class Sine(nn.Module):
    """Sine activation function sin(x) for smooth periodic representations."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sin(x)


def build_activation(name: str) -> nn.Module:
    """Return an activation module for 'tanh', 'silu', or 'sin'."""
    key = name.lower()
    if key == "tanh":
        return nn.Tanh()
    if key == "silu":
        return nn.SiLU()
    if key == "sin":
        return Sine()
    raise ValueError(f"Unknown activation '{name}'. Supported: tanh, silu, sin.")


class HeatPINN(nn.Module):
    """Multi-Layer Perceptron for solving 2D transient heat conduction.

    Architecture:
        - Input: 3 features (x, y, t)
        - 4 hidden layers of 64 units each with tanh activation
        - Output: 1 feature T(x, y, t)
        - Xavier uniform initialization on weights, zeros on biases
    """

    def __init__(
        self,
        input_dim: int = 3,
        hidden_dim: int = 64,
        num_hidden_layers: int = 4,
        output_dim: int = 1,
        fourier_features_enabled: bool = False,
        fourier_num_features: int = 64,
        fourier_sigma: float = 1.0,
        seed: int = 42,
        hard_constraints_enabled: bool = False,
        initial_modes: tuple[tuple[int, int, float], ...] = ((1, 1, 1.0),),
        domain_bounds: tuple[float, float, float, float] = (0.0, 1.0, 0.0, 1.0),
        activation: str = "tanh",
    ) -> None:
        """Initialize HeatPINN layers and apply Xavier initialization.

        Args:
            input_dim: Dimension of input space (default 3: x, y, t).
            hidden_dim: Number of neurons per hidden layer (default 64).
            num_hidden_layers: Number of fully connected hidden layers (default 4).
            output_dim: Dimension of output (default 1: temperature T).
            fourier_features_enabled: Whether to prepend RandomFourierFeatures.
            fourier_num_features: Number of Fourier frequency pairs.
            fourier_sigma: Standard deviation for Fourier frequency matrix.
            seed: Random seed for Fourier feature matrix.
            hard_constraints_enabled: Apply analytical initial and boundary conditions.
            initial_modes: Sine modes as (m, n, amplitude) tuples.
            domain_bounds: Spatial bounds as (x_min, x_max, y_min, y_max).
        """
        super().__init__()
        self.hard_constraints_enabled = hard_constraints_enabled
        self.initial_modes = initial_modes
        self.x_min, self.x_max, self.y_min, self.y_max = domain_bounds
        self.fourier: RandomFourierFeatures | None = None
        net_in_dim = input_dim
        if fourier_features_enabled:
            self.fourier = RandomFourierFeatures(
                in_features=input_dim,
                num_features=fourier_num_features,
                sigma=fourier_sigma,
                seed=seed,
            )
            net_in_dim = self.fourier.out_features

        layers = []

        # First hidden layer
        layers.append(nn.Linear(net_in_dim, hidden_dim))
        layers.append(build_activation(activation))

        # Intermediate hidden layers
        for _ in range(num_hidden_layers - 1):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(build_activation(activation))

        # Output linear layer (no activation function to allow any real value)
        layers.append(nn.Linear(hidden_dim, output_dim))

        self.network = nn.Sequential(*layers)
        self._init_weights()

    def _init_weights(self) -> None:
        """Apply Xavier uniform initialization to weights and zero out biases."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, xyt: torch.Tensor) -> torch.Tensor:
        """Forward pass predicting temperature field.

        Args:
            xyt: Tensor of shape (N, 3) containing coordinates [x, y, t].

        Returns:
            Tensor of shape (N, 1) representing predicted temperature T.
        """
        network_input = self.fourier(xyt) if self.fourier is not None else xyt
        raw_output = self.network(network_input)
        if not self.hard_constraints_enabled:
            return raw_output

        x = (xyt[:, 0:1] - self.x_min) / (self.x_max - self.x_min)
        y = (xyt[:, 1:2] - self.y_min) / (self.y_max - self.y_min)
        t = xyt[:, 2:3]
        initial = initial_condition_torch(x, y, self.initial_modes)
        boundary_factor = x * (1.0 - x) * y * (1.0 - y)
        return initial + t * boundary_factor * raw_output


def build_model(config: PINNConfig) -> HeatPINN:
    """Construct a PINN with architecture and output transform from configuration."""
    modes = tuple(
        (mode.m, mode.n, mode.amplitude) for mode in config.problem.ic.modes
    )
    return HeatPINN(
        input_dim=config.input_dim,
        hidden_dim=config.hidden_dim,
        num_hidden_layers=config.num_hidden_layers,
        output_dim=config.output_dim,
        fourier_features_enabled=config.fourier_features_enabled,
        fourier_num_features=config.fourier_num_features,
        fourier_sigma=config.fourier_sigma,
        seed=config.seed,
        hard_constraints_enabled=config.model.hard_constraints.enabled,
        initial_modes=modes,
        domain_bounds=(config.x_min, config.x_max, config.y_min, config.y_max),
    )
