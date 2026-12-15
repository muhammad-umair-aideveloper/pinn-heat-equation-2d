"""Tests for the explicit finite-difference heat-equation solver."""

import numpy as np
import pytest

from src.config import PINNConfig
from src.fdm import solve_heat_equation


def test_fdm_shape_and_error_against_analytical_solution() -> None:
    """Verify solution dimensions and small error for the exact initial mode."""
    config = PINNConfig(t_max=0.25, eval_times=[0.0, 0.25])

    x, y, times, temperatures = solve_heat_equation(config, grid_size=33)

    assert temperatures.shape == (len(times), len(y), len(x))
    assert times[0] == config.t_min
    assert times[-1] == config.t_max
    X, Y = np.meshgrid(x, y)
    exact = (
        np.sin(np.pi * X)
        * np.sin(np.pi * Y)
        * np.exp(-2.0 * np.pi**2 * config.alpha * config.t_max)
    )
    relative_error = np.linalg.norm(temperatures[-1] - exact) / np.linalg.norm(exact)
    assert relative_error < 0.01


def test_fdm_rejects_unstable_time_step() -> None:
    """Reject explicit time steps above the two-dimensional FTCS limit."""
    with pytest.raises(ValueError, match="stability limit"):
        solve_heat_equation(PINNConfig(), grid_size=10, time_step=1.0)
