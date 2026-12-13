"""Unit tests for HeatPINN model reproducibility, output shape, and error metrics."""

import numpy as np
import torch

from src.metrics import (
    compute_error_summary,
    compute_max_abs_error,
    compute_relative_l2_error,
)
from src.model import HeatPINN
from src.utils import resolve_device, set_global_seed


def test_model_output_shape_and_reproducibility() -> None:
    """Verify HeatPINN output shape (N, 1) and deterministic outputs with fixed seed."""
    set_global_seed(42)
    m1 = HeatPINN(input_dim=3, hidden_dim=64, num_hidden_layers=4, output_dim=1)
    x = torch.rand(25, 3)
    out1 = m1(x)
    assert out1.shape == (25, 1)

    set_global_seed(42)
    m2 = HeatPINN(input_dim=3, hidden_dim=64, num_hidden_layers=4, output_dim=1)
    out2 = m2(x)
    assert torch.allclose(out1, out2, atol=1e-7)


def test_error_metrics_exact_and_perturbed() -> None:
    """Verify relative L2 error and max absolute error calculations."""
    exact = np.array([[1.0, 2.0], [3.0, 4.0]])
    assert compute_relative_l2_error(exact, exact) == 0.0
    assert compute_max_abs_error(exact, exact) == 0.0

    pred = exact + 0.1
    summary = compute_error_summary(pred, exact)
    assert summary["max_abs_error"] > 0.099
    assert summary["rel_l2_error"] > 0.0
    assert abs(summary["rel_l2_error_pct"] - summary["rel_l2_error"] * 100.0) < 1e-9


def test_automatic_device_uses_cuda_when_available(monkeypatch) -> None:
    """Verify automatic device resolution prefers CUDA only when available."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert resolve_device("auto") == torch.device("cuda")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert resolve_device("auto") == torch.device("cpu")


def test_explicit_cpu_device_is_preserved() -> None:
    """Verify an explicit CPU preference is not changed by auto-selection."""
    assert resolve_device("cpu") == torch.device("cpu")
