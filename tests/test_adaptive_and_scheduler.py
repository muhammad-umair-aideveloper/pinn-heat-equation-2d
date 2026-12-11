"""Unit tests for adaptive loss balancing and LR scheduler selection."""

import math

import pytest
import torch
import torch.optim as optim

from src.config import PINNConfig
from src.model import HeatPINN
from src.physics_loss import (
    AdaptiveLossBalancer,
    compute_bc_loss,
    compute_ic_loss,
    compute_pde_residual_loss,
    sample_collocation_points,
)
from src.train import build_scheduler


def test_adaptive_weights_finite_positive_and_update() -> None:
    """Verify AdaptiveLossBalancer produces finite, positive weights after update."""
    cfg = PINNConfig(n_collocation_pde=32, n_collocation_ic=16, n_collocation_bc=16)
    dev = torch.device("cpu")
    model = HeatPINN().to(dev)
    x_p, y_p, t_p, ic_pts, bc_pts = sample_collocation_points(cfg, dev)

    l_pde = compute_pde_residual_loss(model, x_p, y_p, t_p, cfg.alpha)
    l_ic = compute_ic_loss(model, ic_pts)
    l_bc = compute_bc_loss(model, bc_pts)

    balancer = AdaptiveLossBalancer(
        w_pde=cfg.weight_pde, w_ic=cfg.weight_ic, w_bc=cfg.weight_bc, ema=0.9
    )
    w_pde, w_ic, w_bc = balancer.update(l_pde, l_ic, l_bc, model)

    for w in (w_pde, w_ic, w_bc):
        assert math.isfinite(w), f"Weight is not finite: {w}"
        assert w > 0.0, f"Weight must be positive: {w}"


def test_scheduler_config_selection() -> None:
    """Verify build_scheduler returns expected scheduler class or None."""
    model = HeatPINN()
    opt = optim.Adam(model.parameters(), lr=1e-3)

    assert build_scheduler(opt, PINNConfig(scheduler="none")) is None
    assert isinstance(
        build_scheduler(opt, PINNConfig(scheduler="cosine", epochs=10)),
        optim.lr_scheduler.CosineAnnealingLR,
    )
    assert isinstance(
        build_scheduler(opt, PINNConfig(scheduler="step", epochs=10)),
        optim.lr_scheduler.StepLR,
    )
    assert isinstance(
        build_scheduler(opt, PINNConfig(scheduler="exponential", epochs=10)),
        optim.lr_scheduler.ExponentialLR,
    )
    with pytest.raises(ValueError):
        build_scheduler(opt, PINNConfig(scheduler="invalid"))
