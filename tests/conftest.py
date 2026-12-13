"""Shared pytest fixtures for 2D Heat Equation PINN tests."""

import pytest
import torch

from src.config import PINNConfig
from src.model import HeatPINN
from src.utils import set_global_seed


@pytest.fixture
def small_config() -> PINNConfig:
    """Return a small CPU configuration for fast unit tests."""
    return PINNConfig(
        epochs=2,
        n_collocation_pde=32,
        n_collocation_ic=16,
        n_collocation_bc=16,
        log_frequency=1,
        seed=42,
    )


@pytest.fixture
def seeded_model() -> HeatPINN:
    """Return a seeded small HeatPINN model."""
    set_global_seed(42)
    return HeatPINN(input_dim=3, hidden_dim=16, num_hidden_layers=2, output_dim=1)


@pytest.fixture
def cpu_device() -> torch.device:
    """Return the CPU device used by unit tests."""
    return torch.device("cpu")
