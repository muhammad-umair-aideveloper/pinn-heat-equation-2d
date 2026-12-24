"""Physics-informed loss calculation for 2D Heat Equation.

Computes PDE residual using PyTorch autograd (with create_graph=True),
along with initial condition (IC) and Dirichlet boundary condition (BC) losses.
"""

import math
import sys
from pathlib import Path
from typing import Dict, Tuple

import torch
import torch.nn as nn

# Ensure project root is in sys.path for direct script execution
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import PINNConfig
from src.solutions import (
    initial_condition_neumann_torch,
    initial_condition_torch,
    source_term_torch,
)


def sample_collocation_points(
    config: PINNConfig,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample collocation points for PDE interior, initial condition, and boundary condition.

    Args:
        config: Configuration containing sample counts and domain bounds.
        device: Target torch device (e.g., 'cpu').

    Returns:
        Tuple of:
            - x_pde, y_pde, t_pde: Interior coordinates with requires_grad=True
            - ic_pts: Shape (N_ic, 3) at t=0
            - bc_pts: Shape (N_bc, 3) along the 4 spatial boundaries
    """
    n_pde = config.n_collocation_pde
    n_ic = config.n_collocation_ic
    n_bc = config.n_collocation_bc

    # 1. Interior collocation points (x, y, t) in [0, 1]^3
    x_pde = torch.rand(n_pde, 1, device=device, requires_grad=True)
    y_pde = torch.rand(n_pde, 1, device=device, requires_grad=True)
    t_pde = torch.rand(n_pde, 1, device=device, requires_grad=True)

    # 2. Initial condition points (x, y in [0, 1], t = 0)
    x_ic = torch.rand(n_ic, 1, device=device)
    y_ic = torch.rand(n_ic, 1, device=device)
    t_ic = torch.zeros(n_ic, 1, device=device)
    ic_pts = torch.cat([x_ic, y_ic, t_ic], dim=1)

    # 3. Boundary condition points (4 edges, each gets n_bc // 4 points)
    n_edge = n_bc // 4
    # Edge 1: x = 0, y in [0, 1], t in [0, 1]
    e1 = torch.cat(
        [
            torch.zeros(n_edge, 1, device=device),
            torch.rand(n_edge, 1, device=device),
            torch.rand(n_edge, 1, device=device),
        ],
        dim=1,
    )
    # Edge 2: x = 1, y in [0, 1], t in [0, 1]
    e2 = torch.cat(
        [
            torch.ones(n_edge, 1, device=device),
            torch.rand(n_edge, 1, device=device),
            torch.rand(n_edge, 1, device=device),
        ],
        dim=1,
    )
    # Edge 3: y = 0, x in [0, 1], t in [0, 1]
    e3 = torch.cat(
        [
            torch.rand(n_edge, 1, device=device),
            torch.zeros(n_edge, 1, device=device),
            torch.rand(n_edge, 1, device=device),
        ],
        dim=1,
    )
    # Edge 4: y = 1, x in [0, 1], t in [0, 1]
    e4 = torch.cat(
        [
            torch.rand(n_edge, 1, device=device),
            torch.ones(n_edge, 1, device=device),
            torch.rand(n_edge, 1, device=device),
        ],
        dim=1,
    )

    bc_pts = torch.cat([e1, e2, e3, e4], dim=0)

    return x_pde, y_pde, t_pde, ic_pts, bc_pts


def compute_pde_residual_loss(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    t: torch.Tensor,
    alpha: float,
) -> torch.Tensor:
    """Compute mean squared error of the PDE residual: dT/dt - alpha * (d2T/dx2 + d2T/dy2).

    Uses torch.autograd.grad with create_graph=True to maintain the computational
    graph for higher-order derivatives and backpropagation.

    Args:
        model: PINN network predicting T given [x, y, t].
        x: Spatial x coordinates with requires_grad=True (N, 1).
        y: Spatial y coordinates with requires_grad=True (N, 1).
        t: Temporal coordinates with requires_grad=True (N, 1).
        alpha: Thermal diffusivity coefficient.

    Returns:
        Scalar MSE loss of PDE residual.
    """
    residual = compute_pde_residual(model, x, y, t, alpha)
    return torch.mean(residual**2)


def compute_pde_residual(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    t: torch.Tensor,
    alpha: float,
    config: PINNConfig | None = None,
) -> torch.Tensor:
    """Compute pointwise heat-equation residuals with differentiable derivatives.

    Args:
        model: PINN network predicting temperature from coordinates.
        x: Spatial x coordinates with ``requires_grad=True``.
        y: Spatial y coordinates with ``requires_grad=True``.
        t: Time coordinates with ``requires_grad=True``.
        alpha: Thermal diffusivity coefficient.

    Returns:
        One signed PDE residual per input point.
    """
    xyt = torch.cat([x, y, t], dim=1)
    T = model(xyt)

    # First derivatives computed in a single graph traversal
    grad_outputs = torch.ones_like(T)
    T_x, T_y, T_t = torch.autograd.grad(T, (x, y, t), grad_outputs=grad_outputs, create_graph=True)

    # Second spatial derivatives
    T_xx = torch.autograd.grad(T_x, x, grad_outputs=torch.ones_like(T_x), create_graph=True)[0]
    T_yy = torch.autograd.grad(T_y, y, grad_outputs=torch.ones_like(T_y), create_graph=True)[0]

    # Heat equation residual: R = dT/dt - alpha * (d2T/dx2 + d2T/dy2)
    residual = T_t - alpha * (T_xx + T_yy)
    if config is not None and config.problem.source.enabled:
        residual = residual - source_term_torch(xyt, config)

    return residual


def compute_ic_loss(
    model: nn.Module,
    ic_pts: torch.Tensor,
    config: PINNConfig | None = None,
) -> torch.Tensor:
    """Compute initial condition loss at t = 0: T(x, y, 0) = sin(pi*x) * sin(pi*y).

    Args:
        model: PINN network.
        ic_pts: Coordinates [x, y, t=0] of shape (N, 3).

    Returns:
        Scalar MSE loss between predicted T and exact IC.
    """
    T_pred = model(ic_pts)
    x = ic_pts[:, 0:1]
    y = ic_pts[:, 1:2]
    if config is not None:
        x = (x - config.x_min) / (config.x_max - config.x_min)
        y = (y - config.y_min) / (config.y_max - config.y_min)
    modes = (
        tuple((mode.m, mode.n, mode.amplitude) for mode in config.problem.ic.modes)
        if config is not None
        else ((1, 1, 1.0),)
    )
    if config is not None and config.problem.bc_type == "neumann":
        T_exact_ic = initial_condition_neumann_torch(x, y, modes)
    else:
        T_exact_ic = initial_condition_torch(x, y, modes)

    return torch.mean((T_pred - T_exact_ic) ** 2)


def compute_neumann_bc_loss(
    model: nn.Module,
    bc_pts: torch.Tensor,
    x_min: float = 0.0,
    x_max: float = 1.0,
    y_min: float = 0.0,
    y_max: float = 1.0,
    tol: float = 1e-6,
) -> torch.Tensor:
    """Compute homogeneous Neumann BC loss: du/dn = 0 on all four spatial edges."""
    x = bc_pts[:, 0:1].detach().clone().requires_grad_(True)
    y = bc_pts[:, 1:2].detach().clone().requires_grad_(True)
    t = bc_pts[:, 2:3].detach().clone().requires_grad_(True)
    T_pred = model(torch.cat([x, y, t], dim=1))
    grad_outputs = torch.ones_like(T_pred)
    T_x, T_y = torch.autograd.grad(T_pred, (x, y), grad_outputs=grad_outputs, create_graph=True)

    on_x_edge = (x - x_min).abs().lt(tol) | (x - x_max).abs().lt(tol)
    on_y_edge = (y - y_min).abs().lt(tol) | (y - y_max).abs().lt(tol)
    normal_deriv = torch.where(on_x_edge, T_x, torch.zeros_like(T_x)) + torch.where(
        on_y_edge, T_y, torch.zeros_like(T_y)
    )
    return torch.mean(normal_deriv**2)


def compute_bc_loss(
    model: nn.Module,
    bc_pts: torch.Tensor,
    config: PINNConfig | None = None,
) -> torch.Tensor:
    """Compute boundary condition loss (Dirichlet T=0 or Neumann dT/dn=0)."""
    if config is not None and config.problem.bc_type == "neumann":
        return compute_neumann_bc_loss(
            model,
            bc_pts,
            x_min=config.x_min,
            x_max=config.x_max,
            y_min=config.y_min,
            y_max=config.y_max,
        )
    T_pred_bc = model(bc_pts)
    return torch.mean(T_pred_bc**2)


def compute_total_loss(
    model: nn.Module,
    x_pde: torch.Tensor,
    y_pde: torch.Tensor,
    t_pde: torch.Tensor,
    ic_pts: torch.Tensor,
    bc_pts: torch.Tensor,
    config: PINNConfig,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute total weighted loss: w_pde * L_pde + w_ic * L_ic + w_bc * L_bc.

    Args:
        model: PINN network.
        x_pde, y_pde, t_pde: Interior coordinates.
        ic_pts: Initial condition coordinates.
        bc_pts: Boundary condition coordinates.
        config: Configuration containing weights and alpha.

    Returns:
        Tuple of (total_loss_tensor, loss_dict_with_float_values).
    """
    residual = compute_pde_residual(model, x_pde, y_pde, t_pde, config.alpha, config)
    loss_pde = torch.mean(residual**2)
    if config.model.hard_constraints.enabled:
        if config.problem.bc_type == "neumann":
            raise ValueError("Hard constraints are not supported with problem.bc_type='neumann'.")
        loss_ic = torch.zeros((), device=x_pde.device)
        loss_bc = torch.zeros((), device=x_pde.device)
    else:
        loss_ic = compute_ic_loss(model, ic_pts, config)
        loss_bc = compute_bc_loss(model, bc_pts, config)

    total_loss = (
        config.weight_pde * loss_pde + config.weight_ic * loss_ic + config.weight_bc * loss_bc
    )

    losses_dict = {
        "loss_total": total_loss.item(),
        "loss_pde": loss_pde.item(),
        "loss_ic": loss_ic.item(),
        "loss_bc": loss_bc.item(),
    }

    return total_loss, losses_dict


class AdaptiveLossBalancer:
    """Gradient-norm balancing with EMA smoothing for multi-term PINN losses."""

    def __init__(
        self,
        w_pde: float = 1.0,
        w_ic: float = 20.0,
        w_bc: float = 20.0,
        ema: float = 0.9,
    ) -> None:
        self.w_pde = w_pde
        self.w_ic = w_ic
        self.w_bc = w_bc
        self.ema = ema

    def _grad_norm(self, loss: torch.Tensor, model: nn.Module) -> float:
        grads = torch.autograd.grad(
            loss, [p for p in model.parameters() if p.requires_grad],
            retain_graph=True,
            allow_unused=True,
        )
        sq_sum = sum(float(g.detach().pow(2).sum().item()) for g in grads if g is not None)
        return math.sqrt(sq_sum) + 1e-8

    def update(
        self,
        loss_pde: torch.Tensor,
        loss_ic: torch.Tensor,
        loss_bc: torch.Tensor,
        model: nn.Module,
    ) -> Tuple[float, float, float]:
        """Update weights based on inverse gradient norms with EMA smoothing."""
        g_pde = self._grad_norm(loss_pde, model)
        g_ic = self._grad_norm(loss_ic, model)
        g_bc = self._grad_norm(loss_bc, model)

        mean_g = (g_pde + g_ic + g_bc) / 3.0
        target_pde = max(mean_g / g_pde, 1e-3)
        target_ic = max(mean_g / g_ic, 1e-3)
        target_bc = max(mean_g / g_bc, 1e-3)

        self.w_pde = self.ema * self.w_pde + (1.0 - self.ema) * target_pde
        self.w_ic = self.ema * self.w_ic + (1.0 - self.ema) * target_ic
        self.w_bc = self.ema * self.w_bc + (1.0 - self.ema) * target_bc
        return self.w_pde, self.w_ic, self.w_bc
