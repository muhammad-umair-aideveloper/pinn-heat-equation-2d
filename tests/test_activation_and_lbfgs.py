"""Unit tests for activation function options and L-BFGS fine-tuning stage."""

import pytest
import torch

from src.config import PINNConfig
from src.model import HeatPINN, Sine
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
