"""Unit tests for homogeneous Neumann boundary condition variant."""

import pytest
import torch
import torch.nn as nn

from src.config import PINNConfig
from src.physics_loss import (
    compute_bc_loss,
    compute_pde_residual_loss,
    compute_total_loss,
    sample_collocation_points,
)
from src.solutions import exact_solution_neumann_torch


class ExactNeumannModule(nn.Module):
    """Wrapper module evaluating the exact cosine-mode Neumann solution."""

    def __init__(self, config: PINNConfig) -> None:
        super().__init__()
        self.config = config

    def forward(self, xyt: torch.Tensor) -> torch.Tensor:
        return exact_solution_neumann_torch(xyt, self.config)


def test_neumann_exact_satisfies_pde_and_bc() -> None:
    """Exact cosine-mode solution has ~0 PDE residual and ~0 Neumann BC loss."""
    cfg = PINNConfig()
    cfg.problem.bc_type = "neumann"
    exact_mod = ExactNeumannModule(cfg)

    torch.manual_seed(0)
    x = torch.rand(64, 1, dtype=torch.float64, requires_grad=True)
    y = torch.rand(64, 1, dtype=torch.float64, requires_grad=True)
    t = torch.rand(64, 1, dtype=torch.float64, requires_grad=True)
    pde_loss = compute_pde_residual_loss(exact_mod, x, y, t, alpha=cfg.alpha)
    assert pde_loss.item() < 1e-10

    n_edge = 16
    e1 = torch.cat([torch.zeros(n_edge, 1), torch.rand(n_edge, 1), torch.rand(n_edge, 1)], dim=1)
    e2 = torch.cat([torch.ones(n_edge, 1), torch.rand(n_edge, 1), torch.rand(n_edge, 1)], dim=1)
    e3 = torch.cat([torch.rand(n_edge, 1), torch.zeros(n_edge, 1), torch.rand(n_edge, 1)], dim=1)
    e4 = torch.cat([torch.rand(n_edge, 1), torch.ones(n_edge, 1), torch.rand(n_edge, 1)], dim=1)
    bc_pts = torch.cat([e1, e2, e3, e4], dim=0).to(torch.float64)
    bc_loss = compute_bc_loss(exact_mod, bc_pts, cfg)
    assert bc_loss.item() < 1e-10


def test_dirichlet_default_and_hard_constraint_guard() -> None:
    """Default bc_type is dirichlet; hard_constraints + neumann raises ValueError."""
    assert PINNConfig().problem.bc_type == "dirichlet"

    cfg = PINNConfig(n_collocation_pde=16, n_collocation_ic=8, n_collocation_bc=8)
    cfg.problem.bc_type = "neumann"
    cfg.model.hard_constraints.enabled = True
    exact_mod = ExactNeumannModule(cfg)
    xp, yp, tp, ic, bc = sample_collocation_points(cfg, torch.device("cpu"))
    with pytest.raises(ValueError, match="Hard constraints are not supported"):
        compute_total_loss(exact_mod, xp, yp, tp, ic, bc, cfg)
