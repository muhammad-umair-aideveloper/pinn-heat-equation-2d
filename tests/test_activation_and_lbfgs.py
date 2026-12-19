"""Unit tests for activation function options and L-BFGS fine-tuning stage."""

import math
from pathlib import Path

import pytest
import torch

from src.config import PINNConfig
from src.model import HeatPINN, Sine
from src.train import train_pinn
from src.utils import set_global_seed


@pytest.mark.parametrize("act_name", ["tanh", "silu", "sin"])
def test_activation_builds_and_outputs_finite_shape(act_name: str) -> None:
    """Each supported activation builds cleanly and returns finite (N, 1) outputs."""
    model = HeatPINN(activation=act_name)
    x = torch.rand(12, 3)
    out = model(x)
    assert out.shape == (12, 1)
    assert torch.isfinite(out).all()


def test_default_activation_is_tanh_and_unknown_raises() -> None:
    """Default activation is tanh and unknown activation name raises ValueError."""
    cfg = PINNConfig()
    assert cfg.activation == "tanh"

    set_global_seed(42)
    m_default = HeatPINN()
    set_global_seed(42)
    m_tanh = HeatPINN(activation="tanh")
    x = torch.rand(8, 3)
    assert torch.allclose(m_default(x), m_tanh(x), atol=1e-7)

    with pytest.raises(ValueError, match="Unknown activation"):
        HeatPINN(activation="relu_invalid")

    assert isinstance(Sine()(torch.tensor([0.0])), torch.Tensor)


def test_lbfgs_stage_runs_and_disabled_by_default(tmp_path: Path) -> None:
    """L-BFGS stage runs 3 iterations on a tiny model without NaN; disabled by default."""
    assert PINNConfig().lbfgs_enabled is False

    cfg = PINNConfig(
        epochs=2,
        hidden_dim=8,
        num_hidden_layers=2,
        n_collocation_pde=32,
        n_collocation_ic=16,
        n_collocation_bc=16,
        log_frequency=1,
        lbfgs_enabled=True,
        lbfgs_max_iter=3,
        lbfgs_lr=0.5,
        results_dir=tmp_path,
        model_path=tmp_path / "pinn.pt",
        loss_curve_path=tmp_path / "loss_curve.png",
        metrics_path=tmp_path / "metrics.md",
        gif_path=tmp_path / "heat.gif",
    )
    hist = train_pinn(cfg)
    assert all(math.isfinite(v) for v in hist["loss_total"])
    assert (tmp_path / "best_pinn.pt").exists()
    assert (tmp_path / "pinn.pt").exists()
