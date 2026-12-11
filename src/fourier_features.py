"""Random Fourier Feature embedding layer for PINN inputs."""

import math

import torch
import torch.nn as nn


class RandomFourierFeatures(nn.Module):
    """Maps input coordinates x in R^d to [sin(2*pi*B*x), cos(2*pi*B*x)] in R^(2*m).

    Args:
        in_features: Input coordinate dimension (e.g., 3 for x, y, t).
        num_features: Number of Fourier frequency pairs m (output dim is 2*m).
        sigma: Standard deviation of the Gaussian frequency matrix B.
        seed: Random seed for deterministic frequency matrix initialization.
    """

    def __init__(
        self,
        in_features: int = 3,
        num_features: int = 64,
        sigma: float = 1.0,
        seed: int = 42,
    ) -> None:
        super().__init__()
        generator = torch.Generator()
        generator.manual_seed(seed)
        b_matrix = torch.randn(in_features, num_features, generator=generator) * sigma
        self.register_buffer("b_matrix", b_matrix)
        self.out_features = 2 * num_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Project input coordinates into Fourier feature space."""
        proj = 2.0 * math.pi * (x @ self.b_matrix)
        return torch.cat([torch.sin(proj), torch.cos(proj)], dim=-1)
