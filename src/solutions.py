"""Analytical solutions and forcing terms for configured heat-equation variants."""

import math
from typing import Sequence

import numpy as np
import torch

from src.config import ModeConfig, PINNConfig


def initial_condition_torch(
    x: torch.Tensor, y: torch.Tensor, modes: Sequence[tuple[int, int, float]]
) -> torch.Tensor:
    """Evaluate the configured sine-mode initial temperature field."""
    result = torch.zeros_like(x)
    for m, n, amplitude in modes:
        result = result + amplitude * torch.sin(math.pi * m * x) * torch.sin(math.pi * n * y)
    return result


def initial_condition_neumann_torch(
    x: torch.Tensor, y: torch.Tensor, modes: Sequence[tuple[int, int, float]]
) -> torch.Tensor:
    """Evaluate the configured cosine-mode initial temperature field for Neumann BCs."""
    result = torch.zeros_like(x)
    for m, n, amplitude in modes:
        result = result + amplitude * torch.cos(math.pi * m * x) * torch.cos(math.pi * n * y)
    return result


def exact_solution_neumann_torch(xyt: torch.Tensor, config: PINNConfig) -> torch.Tensor:
    """Evaluate the exact cosine-mode solution for homogeneous Neumann BCs."""
    lx = config.x_max - config.x_min
    ly = config.y_max - config.y_min
    x = xyt[:, 0:1] - config.x_min
    y = xyt[:, 1:2] - config.y_min
    t = xyt[:, 2:3] - config.t_min
    result = torch.zeros_like(x)
    for mode in config.problem.ic.modes:
        lam = config.alpha * (math.pi**2) * ((mode.m / lx) ** 2 + (mode.n / ly) ** 2)
        result = (
            result
            + mode.amplitude
            * torch.cos(math.pi * mode.m * x / lx)
            * torch.cos(math.pi * mode.n * y / ly)
            * torch.exp(-lam * t)
        )
    return result


def exact_solution_torch(xyt: torch.Tensor, config: PINNConfig) -> torch.Tensor:
    """Evaluate the configured analytical temperature field."""
    x = (xyt[:, 0:1] - config.x_min) / (config.x_max - config.x_min)
    y = (xyt[:, 1:2] - config.y_min) / (config.y_max - config.y_min)
    elapsed = xyt[:, 2:3] - config.t_min
    result = torch.zeros_like(x)
    for mode in config.problem.ic.modes:
        eigenvalue = math.pi**2 * (
            (mode.m / (config.x_max - config.x_min)) ** 2
            + (mode.n / (config.y_max - config.y_min)) ** 2
        )
        decay_rate = 1.0 if config.problem.source.enabled else config.alpha * eigenvalue
        result = result + mode.amplitude * torch.sin(
            math.pi * mode.m * x
        ) * torch.sin(math.pi * mode.n * y) * torch.exp(-decay_rate * elapsed)
    return result


def source_term_torch(xyt: torch.Tensor, config: PINNConfig) -> torch.Tensor:
    """Evaluate the closed-form forcing for the manufactured solution."""
    result = torch.zeros_like(xyt[:, 0:1])
    if not config.problem.source.enabled:
        return result

    x = (xyt[:, 0:1] - config.x_min) / (config.x_max - config.x_min)
    y = (xyt[:, 1:2] - config.y_min) / (config.y_max - config.y_min)
    elapsed = xyt[:, 2:3] - config.t_min
    for mode in config.problem.ic.modes:
        eigenvalue = math.pi**2 * (
            (mode.m / (config.x_max - config.x_min)) ** 2
            + (mode.n / (config.y_max - config.y_min)) ** 2
        )
        field = mode.amplitude * torch.sin(
            math.pi * mode.m * x
        ) * torch.sin(math.pi * mode.n * y) * torch.exp(-elapsed)
        result = result + (config.alpha * eigenvalue - 1.0) * field
    return result


def exact_solution_np(
    x: np.ndarray,
    y: np.ndarray,
    t: float,
    alpha: float,
    modes: Sequence[ModeConfig] = (ModeConfig(),),
    source_enabled: bool = False,
    x_bounds: tuple[float, float] = (0.0, 1.0),
    y_bounds: tuple[float, float] = (0.0, 1.0),
    t_min: float = 0.0,
) -> np.ndarray:
    """Evaluate the configured exact field with NumPy for plotting and metrics."""
    x_normalized = (x - x_bounds[0]) / (x_bounds[1] - x_bounds[0])
    y_normalized = (y - y_bounds[0]) / (y_bounds[1] - y_bounds[0])
    elapsed = t - t_min
    result = np.zeros_like(x, dtype=float)
    for mode in modes:
        eigenvalue = np.pi**2 * (
            (mode.m / (x_bounds[1] - x_bounds[0])) ** 2
            + (mode.n / (y_bounds[1] - y_bounds[0])) ** 2
        )
        decay_rate = 1.0 if source_enabled else alpha * eigenvalue
        result += (
            mode.amplitude
            * np.sin(np.pi * mode.m * x_normalized)
            * np.sin(np.pi * mode.n * y_normalized)
            * np.exp(-decay_rate * elapsed)
        )
    return result
