"""Create a compact animated PINN-versus-analytical heatmap."""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.compare_fdm import find_latest_run_dir, load_run_model
from src.config import PINNConfig, load_config
from src.model import HeatPINN
from src.visualize import exact_solution_np

MAX_GIF_BYTES = 2_000_000
FRAME_WIDTH = 360
FRAME_HEIGHT = 220
HEATMAP_SIZE = 166
COLORMAP_STOPS = np.asarray(
    [
        (0, 0, 4),
        (31, 12, 72),
        (85, 15, 109),
        (136, 34, 106),
        (186, 54, 85),
        (227, 89, 51),
        (249, 140, 10),
        (249, 201, 50),
        (252, 255, 164),
    ],
    dtype=np.uint8,
)


def build_palette() -> list[int]:
    """Return a shared 256-color palette for all animation frames."""
    stop_positions = np.linspace(0.0, 1.0, len(COLORMAP_STOPS))
    palette_positions = np.linspace(0.0, 1.0, 216)
    colors = np.column_stack(
        [
            np.interp(palette_positions, stop_positions, COLORMAP_STOPS[:, channel])
            for channel in range(3)
        ]
    ).astype(np.uint8)
    grayscale = np.repeat(
        np.linspace(0, 255, 40, dtype=np.uint8)[:, None], 3, axis=1
    )
    return np.concatenate((colors, grayscale), axis=0).flatten().tolist()


def generate_comparison_gif(
    model: HeatPINN,
    config: PINNConfig,
    device: torch.device,
    save_path: Path,
    grid_size: int = 50,
    frame_count: int | None = None,
    fps: int | None = None,
) -> int:
    """Render a compact two-panel GIF and return its size in bytes.

    Args:
        model: Trained PINN model.
        config: Domain, diffusivity, and default animation settings.
        device: Device on which the model is evaluated.
        save_path: Destination GIF path.
        grid_size: Number of spatial nodes along each axis.
        frame_count: Number of frames over the configured time interval.
        fps: Playback frames per second.

    Returns:
        The saved GIF size in bytes.

    Raises:
        ValueError: If grid, frame count, or playback speed is invalid.
        RuntimeError: If the resulting file exceeds the 2 MiB size limit.
    """
    count = config.gif_frames if frame_count is None else frame_count
    playback_fps = config.gif_fps if fps is None else fps
    if grid_size < 2 or count < 2 or playback_fps <= 0:
        raise ValueError("grid_size and frame_count must be >= 2; fps must be positive")

    model.eval()
    x = np.linspace(config.x_min, config.x_max, grid_size)
    y = np.linspace(config.y_min, config.y_max, grid_size)
    X, Y = np.meshgrid(x, y)
    time_values = np.linspace(config.t_min, config.t_max, count)
    x_tensor = torch.as_tensor(X.reshape(-1), dtype=torch.float32, device=device)
    y_tensor = torch.as_tensor(Y.reshape(-1), dtype=torch.float32, device=device)
    predictions: list[np.ndarray] = []
    exact_fields: list[np.ndarray] = []
    with torch.no_grad():
        for current_time in time_values:
            time_tensor = torch.full_like(x_tensor, float(current_time))
            coordinates = torch.stack((x_tensor, y_tensor, time_tensor), dim=1)
            predictions.append(
                model(coordinates).cpu().numpy().reshape(grid_size, grid_size)
            )
            exact_fields.append(
                exact_solution_np(X, Y, float(current_time), config.alpha, config)
            )

    minimum = min(0.0, *(float(np.min(field)) for field in predictions + exact_fields))
    maximum = max(float(np.max(field)) for field in predictions + exact_fields)
    value_range = max(maximum - minimum, np.finfo(float).eps)
    palette = build_palette()
    frames: list[Image.Image] = []
    for current_time, prediction, exact in zip(time_values, predictions, exact_fields):
        frame = Image.new("P", (FRAME_WIDTH, FRAME_HEIGHT), color=255)
        frame.putpalette(palette)
        draw = ImageDraw.Draw(frame)
        for left, field, title in (
            (8, prediction, "PINN"),
            (186, exact, "Analytical"),
        ):
            normalized = np.clip((field - minimum) / value_range, 0.0, 1.0)
            indices = np.rint(normalized * 215).astype(np.uint8)
            heatmap = Image.fromarray(indices, mode="P").resize(
                (HEATMAP_SIZE, HEATMAP_SIZE), Image.Resampling.NEAREST
            )
            heatmap.putpalette(palette)
            frame.paste(heatmap, (left, 32))
            draw.text((left, 12), title, fill=254)
        draw.text((8, 204), f"t = {current_time:.4f}", fill=254)
        frames.append(frame)

    save_path.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        save_path,
        save_all=True,
        append_images=frames[1:],
        duration=round(1000 / playback_fps),
        loop=0,
        optimize=True,
        disposal=2,
    )
    file_size = save_path.stat().st_size
    if file_size > MAX_GIF_BYTES:
        save_path.unlink()
        raise RuntimeError(
            f"GIF exceeds the 2 MB limit ({file_size} bytes); reduce frame_count or grid_size"
        )
    return file_size


def parse_args() -> argparse.Namespace:
    """Parse the run-directory option."""
    parser = argparse.ArgumentParser(description="Create a compact PINN-versus-exact GIF.")
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="Run directory; defaults to the most recently modified results checkpoint",
    )
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    run_dir = arguments.run_dir or find_latest_run_dir()
    config_path = run_dir / "config.yaml"
    config = load_config(config_path) if config_path.exists() else PINNConfig()
    model, device, _ = load_run_model(run_dir, config)
    output_path = run_dir / "pinn_vs_exact.gif"
    size = generate_comparison_gif(model, config, device, output_path)
    print(f"Saved {output_path} ({size} bytes)")
