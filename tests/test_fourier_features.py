"""Unit tests for RandomFourierFeatures and HeatPINN Fourier integration."""

import torch

from src.fourier_features import RandomFourierFeatures
from src.model import HeatPINN
from src.utils import set_global_seed


def test_fourier_layer_output_shape_and_determinism() -> None:
    """Verify RandomFourierFeatures output shape (N, 2*m) and seeded determinism."""
    f1 = RandomFourierFeatures(in_features=3, num_features=32, sigma=2.0, seed=42)
    f2 = RandomFourierFeatures(in_features=3, num_features=32, sigma=2.0, seed=42)
    x = torch.rand(10, 3)
    out1 = f1(x)
    out2 = f2(x)
    assert out1.shape == (10, 64)
    assert torch.allclose(out1, out2, atol=1e-7)


def test_model_disabled_by_default_unchanged() -> None:
    """Verify HeatPINN with fourier_features_enabled=False matches default HeatPINN."""
    x = torch.rand(16, 3)
    set_global_seed(42)
    m_default = HeatPINN()
    out_default = m_default(x)

    set_global_seed(42)
    m_flag_false = HeatPINN(fourier_features_enabled=False)
    out_flag_false = m_flag_false(x)
    assert m_flag_false.fourier is None
    assert torch.allclose(out_default, out_flag_false, atol=1e-7)


def test_model_with_fourier_enabled_shape() -> None:
    """Verify HeatPINN with fourier_features_enabled=True outputs (N, 1)."""
    m = HeatPINN(fourier_features_enabled=True, fourier_num_features=32, fourier_sigma=1.5, seed=42)
    x = torch.rand(12, 3)
    out = m(x)
    assert m.fourier is not None
    assert out.shape == (12, 1)
