"""Core unit tests for fixtures, sampling, and autograd graph integrity."""

import torch

from src.config import PINNConfig
from src.model import HeatPINN
from src.physics_loss import (
    compute_bc_loss,
    compute_ic_loss,
    compute_pde_residual_loss,
    sample_collocation_points,
)


def test_sampled_points_cover_initial_and_all_boundaries(
    small_config: PINNConfig, cpu_device: torch.device
) -> None:
    """Verify IC and BC tensors have exact expected coordinates."""
    x, y, t, ic, bc = sample_collocation_points(small_config, cpu_device)

    assert x.shape == (32, 1)
    assert y.shape == (32, 1)
    assert t.shape == (32, 1)
    assert x.requires_grad and y.requires_grad and t.requires_grad
    assert ic.shape == (16, 3)
    assert torch.count_nonzero(ic[:, 2]).item() == 0
    assert bc.shape == (16, 3)

    edge_size = 4
    assert torch.count_nonzero(bc[:edge_size, 0]).item() == 0
    assert torch.count_nonzero(bc[edge_size : 2 * edge_size, 0] - 1.0).item() == 0
    assert torch.count_nonzero(bc[2 * edge_size : 3 * edge_size, 1]).item() == 0
    assert torch.count_nonzero(bc[3 * edge_size : 4 * edge_size, 1] - 1.0).item() == 0


def test_ic_and_bc_losses_reach_zero_for_exact_fields(
    seeded_model: HeatPINN, cpu_device: torch.device
) -> None:
    """Verify edge-case constant zero fields produce exact zero IC/BC losses."""
    ic = torch.tensor(
        [[0.25, 0.25, 0.0], [0.5, 0.5, 0.0], [1.0, 1.0, 0.0]],
        dtype=torch.float32,
        device=cpu_device,
    )
    ic_model = _ExactFunctionsModel(initial_field=True)
    bc = torch.tensor(
        [[0.0, 0.25, 0.3], [1.0, 0.75, 0.4], [0.25, 0.0, 0.5], [0.75, 1.0, 0.6]],
        dtype=torch.float32,
        device=cpu_device,
    )
    bc_model = _ExactFunctionsModel(initial_field=False)

    assert compute_ic_loss(ic_model, ic).item() < 1e-12
    assert compute_bc_loss(bc_model, bc).item() == 0.0


def test_pde_autograd_graph_has_second_derivatives(
    seeded_model: HeatPINN, cpu_device: torch.device
) -> None:
    """Verify PDE loss retains a differentiable autograd graph."""
    x = torch.rand(8, 1, device=cpu_device, requires_grad=True)
    y = torch.rand(8, 1, device=cpu_device, requires_grad=True)
    t = torch.rand(8, 1, device=cpu_device, requires_grad=True)

    loss = compute_pde_residual_loss(seeded_model, x, y, t, alpha=0.01)

    assert loss.requires_grad
    assert loss.grad_fn is not None
    loss.backward()
    gradients = [
        parameter.grad
        for parameter in seeded_model.parameters()
        if parameter.grad is not None
    ]
    assert gradients
    assert all(torch.isfinite(gradient).all() for gradient in gradients)


class _ExactFunctionsModel(torch.nn.Module):
    """Small test model with exact initial and boundary fields."""

    def __init__(self, initial_field: bool) -> None:
        super().__init__()
        self.initial_field = initial_field

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        if self.initial_field:
            x = points[:, 0:1]
            y = points[:, 1:2]
            return torch.sin(torch.pi * x) * torch.sin(torch.pi * y)
        return torch.zeros_like(points[:, 0:1])
