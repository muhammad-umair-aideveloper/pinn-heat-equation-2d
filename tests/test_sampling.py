"""Tests for uniform and residual-adaptive collocation sampling."""

import torch

from src.config import PINNConfig
from src.model import HeatPINN
from src.sampling import (
    merge_adaptive_points,
    sample_uniform_points,
    select_top_residual_points,
)


def test_uniform_candidate_pool_stays_inside_configured_domain() -> None:
    """Verify every sampled candidate respects non-default domain bounds."""
    config = PINNConfig(
        x_min=2.0,
        x_max=3.0,
        y_min=-2.0,
        y_max=-1.0,
        t_min=0.2,
        t_max=0.8,
        eval_times=[0.2, 0.5, 0.8],
    )
    points = sample_uniform_points(config, num_points=128, device=torch.device("cpu"))

    assert points.shape == (128, 3)
    assert torch.all((points[:, 0] >= 2.0) & (points[:, 0] <= 3.0))
    assert torch.all((points[:, 1] >= -2.0) & (points[:, 1] <= -1.0))
    assert torch.all((points[:, 2] >= 0.2) & (points[:, 2] <= 0.8))


def test_residual_ranking_returns_only_candidate_points() -> None:
    """Verify residual-ranked selection returns a correctly sized candidate subset."""
    model = HeatPINN(hidden_dim=16, num_hidden_layers=2)
    candidates = sample_uniform_points(
        PINNConfig(), num_points=12, device=torch.device("cpu")
    )
    selected = select_top_residual_points(model, candidates, alpha=0.01, num_points=3)

    assert selected.shape == (3, 3)
    assert not selected.requires_grad
    assert all(any(torch.equal(point, candidate) for candidate in candidates) for point in selected)


def test_adaptive_merge_respects_cap_and_disabled_is_unchanged() -> None:
    """Verify the adaptive point cap and identity of the disabled path."""
    uniform = torch.zeros(4, 3)
    adaptive = torch.arange(18, dtype=torch.float32).reshape(6, 3)

    merged = merge_adaptive_points(uniform, adaptive, max_points=2)
    assert merged.shape == (6, 3)
    assert torch.equal(merged[-2:], adaptive[-2:])

    unchanged = merge_adaptive_points(uniform, adaptive, max_points=2, enabled=False)
    assert unchanged is uniform
