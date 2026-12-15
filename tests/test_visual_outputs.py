"""Tests for compact PINN visualization outputs."""

from pathlib import Path

from PIL import Image
import torch

from scripts.make_gif import generate_comparison_gif
from src.config import PINNConfig
from src.model import HeatPINN


def test_comparison_gif_is_animated_and_under_size_limit(tmp_path: Path) -> None:
    """Verify the two-panel visualization saves all requested compact frames."""
    config = PINNConfig(gif_frames=4, gif_fps=5)
    model = HeatPINN(input_dim=3, hidden_dim=8, num_hidden_layers=1)
    output_path = tmp_path / "pinn_vs_exact.gif"

    size = generate_comparison_gif(
        model,
        config,
        torch.device("cpu"),
        output_path,
        grid_size=12,
    )

    with Image.open(output_path) as image:
        assert image.n_frames == 4
    assert size <= 2_000_000
