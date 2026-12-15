"""Explicit finite-difference solver for the configured 2D heat equation."""

import math
from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray

from src.config import PINNConfig

FloatArray: TypeAlias = NDArray[np.float64]


def solve_heat_equation(
    config: PINNConfig,
    grid_size: int = 50,
    time_step: float | None = None,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """Solve the heat equation with FTCS and zero Dirichlet boundaries.

    The initial field matches ``compute_ic_loss`` in ``src.physics_loss``:
    ``sin(pi*x) * sin(pi*y)``. The grid and diffusivity come from ``config``.
    If ``time_step`` is omitted, the solver chooses a stable step that reaches
    ``config.t_max`` exactly.

    Args:
        config: Heat-equation domain and diffusivity configuration.
        grid_size: Number of equally spaced nodes along each spatial axis.
        time_step: Optional requested FTCS step in the same units as time.

    Returns:
        Tuple ``(x, y, times, temperatures)``. Temperatures have shape
        ``(len(times), grid_size, grid_size)`` with y as the first spatial axis.

    Raises:
        ValueError: If the grid or time step is invalid, unstable, or the
            configured initial condition conflicts with zero edge values.
    """
    if grid_size < 3:
        raise ValueError("grid_size must be at least 3")

    x = np.linspace(config.x_min, config.x_max, grid_size, dtype=np.float64)
    y = np.linspace(config.y_min, config.y_max, grid_size, dtype=np.float64)
    dx = float(x[1] - x[0])
    dy = float(y[1] - y[0])
    stable_step = 1.0 / (
        2.0 * config.alpha * (1.0 / (dx * dx) + 1.0 / (dy * dy))
    )
    duration = config.t_max - config.t_min

    if time_step is None:
        step_count = math.ceil(duration / stable_step)
        actual_step = duration / step_count
    else:
        if not math.isfinite(time_step) or time_step <= 0.0:
            raise ValueError("time_step must be a finite positive number")
        if time_step > stable_step:
            raise ValueError(
                f"time_step {time_step:g} exceeds the FTCS stability limit "
                f"{stable_step:g}"
            )
        actual_step = time_step

    X, Y = np.meshgrid(x, y)
    temperature = np.sin(np.pi * X) * np.sin(np.pi * Y)
    edge_values = np.concatenate(
        (temperature[0], temperature[-1], temperature[:, 0], temperature[:, -1])
    )
    if not np.allclose(edge_values, 0.0, atol=1e-12):
        raise ValueError(
            "The configured initial condition sin(pi*x)sin(pi*y) is "
            "incompatible with zero boundary conditions on this domain"
        )
    temperature[[0, -1], :] = 0.0
    temperature[:, [0, -1]] = 0.0

    times = [float(config.t_min)]
    frames = [temperature.copy()]
    current_time = config.t_min
    while current_time < config.t_max:
        dt = min(actual_step, config.t_max - current_time)
        center = temperature[1:-1, 1:-1]
        temperature_next = temperature.copy()
        temperature_next[1:-1, 1:-1] = center + config.alpha * dt * (
            (temperature[1:-1, 2:] - 2.0 * center + temperature[1:-1, :-2]) / dx**2
            + (temperature[2:, 1:-1] - 2.0 * center + temperature[:-2, 1:-1]) / dy**2
        )
        temperature = temperature_next
        current_time = min(current_time + dt, config.t_max)
        times.append(float(current_time))
        frames.append(temperature.copy())

    return x, y, np.asarray(times), np.stack(frames)
