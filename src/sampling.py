"""Uniform and residual-ranked collocation sampling for the heat equation PINN."""

import torch
import torch.nn as nn

from src.config import PINNConfig
from src.physics_loss import compute_pde_residual


def sample_uniform_points(
    config: PINNConfig,
    num_points: int,
    device: torch.device,
) -> torch.Tensor:
    """Sample candidate coordinates uniformly across the configured space-time domain.

    Args:
        config: Configuration containing spatial and temporal domain bounds.
        num_points: Number of candidate coordinates to sample.
        device: Target torch device.

    Returns:
        A tensor of shape ``(num_points, 3)`` containing ``(x, y, t)``.

    Raises:
        ValueError: If ``num_points`` is not positive.
    """
    if num_points <= 0:
        raise ValueError("num_points must be positive")
    bounds = (
        (config.x_min, config.x_max),
        (config.y_min, config.y_max),
        (config.t_min, config.t_max),
    )
    coordinates = [
        low + (high - low) * torch.rand(num_points, 1, device=device)
        for low, high in bounds
    ]
    return torch.cat(coordinates, dim=1)


def select_top_residual_points(
    model: nn.Module,
    candidates: torch.Tensor,
    alpha: float,
    num_points: int,
) -> torch.Tensor:
    """Select candidate coordinates with the largest absolute PDE residual.

    Args:
        model: PINN model to evaluate.
        candidates: Candidate coordinates with shape ``(N, 3)``.
        alpha: Thermal diffusivity coefficient.
        num_points: Number of highest-residual candidates to return.

    Returns:
        Detached coordinates ordered by descending residual magnitude.

    Raises:
        ValueError: If candidate shape or selection size is invalid.
    """
    if candidates.ndim != 2 or candidates.shape[1] != 3:
        raise ValueError("candidates must have shape (N, 3)")
    if num_points <= 0 or num_points > candidates.shape[0]:
        raise ValueError("num_points must be between 1 and the candidate count")

    coordinates = candidates.detach()
    x = coordinates[:, 0:1].clone().requires_grad_(True)
    y = coordinates[:, 1:2].clone().requires_grad_(True)
    t = coordinates[:, 2:3].clone().requires_grad_(True)
    residual = compute_pde_residual(model, x, y, t, alpha)
    indices = torch.topk(residual.detach().abs().flatten(), k=num_points).indices
    return coordinates[indices].detach()


def merge_adaptive_points(
    uniform_points: torch.Tensor,
    adaptive_points: torch.Tensor | None,
    max_points: int,
    enabled: bool = True,
) -> torch.Tensor:
    """Append recent adaptive points to uniform collocation points within a cap.

    Args:
        uniform_points: Current uniform points with shape ``(N, 3)``.
        adaptive_points: Previously selected points, or ``None``.
        max_points: Maximum number of adaptive points retained.
        enabled: Whether adaptive points should be appended.

    Returns:
        Uniform points followed by up to ``max_points`` adaptive points.
    """
    if (
        not enabled
        or adaptive_points is None
        or adaptive_points.numel() == 0
        or max_points <= 0
    ):
        return uniform_points
    retained = adaptive_points[-max_points:]
    return torch.cat((uniform_points, retained), dim=0)
