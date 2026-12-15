"""Compare a PINN checkpoint, explicit FDM solution, and analytical solution."""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import PINNConfig, load_config
from src.fdm import solve_heat_equation
from src.metrics import compute_error_summary
from src.model import HeatPINN
from src.utils import load_checkpoint, resolve_device
from src.visualize import exact_solution_np


def find_latest_run_dir(results_root: Path = Path("results")) -> Path:
    """Return the directory containing the most recently modified checkpoint."""
    checkpoints = list(results_root.rglob("best_pinn.pt"))
    checkpoints.extend(results_root.rglob("pinn.pt"))
    if not checkpoints:
        raise FileNotFoundError(f"No PINN checkpoint found under {results_root}")
    return max(checkpoints, key=lambda path: path.stat().st_mtime).parent


def load_run_model(run_dir: Path, config: PINNConfig) -> tuple[HeatPINN, torch.device, Path]:
    """Load the best available checkpoint and construct its matching model."""
    best_checkpoint = run_dir / "best_pinn.pt"
    checkpoint_path = best_checkpoint if best_checkpoint.exists() else run_dir / "pinn.pt"
    device = resolve_device(config.device)
    checkpoint = load_checkpoint(checkpoint_path, device)
    model = HeatPINN(
        input_dim=config.input_dim,
        hidden_dim=config.hidden_dim,
        num_hidden_layers=config.num_hidden_layers,
        output_dim=config.output_dim,
        fourier_features_enabled=config.fourier_features_enabled,
        fourier_num_features=config.fourier_num_features,
        fourier_sigma=config.fourier_sigma,
        seed=config.seed,
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, device, checkpoint_path


def evaluate_pinn(
    model: HeatPINN,
    device: torch.device,
    x: np.ndarray,
    y: np.ndarray,
    times: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Evaluate the model on every requested time and return elapsed seconds."""
    X, Y = np.meshgrid(x, y)
    x_flat = torch.as_tensor(X.reshape(-1), dtype=torch.float32, device=device)
    y_flat = torch.as_tensor(Y.reshape(-1), dtype=torch.float32, device=device)
    predictions = []
    start = time.perf_counter()
    with torch.no_grad():
        for current_time in times:
            t_flat = torch.full_like(x_flat, float(current_time))
            points = torch.stack((x_flat, y_flat, t_flat), dim=1)
            predictions.append(
                model(points).detach().cpu().numpy().reshape(len(y), len(x))
            )
    return np.stack(predictions), time.perf_counter() - start


def save_comparison_plot(
    x: np.ndarray,
    y: np.ndarray,
    time_value: float,
    pinn: np.ndarray,
    fdm: np.ndarray,
    exact: np.ndarray,
    save_path: Path,
) -> None:
    """Save a final-time field comparison with shared field and error scales."""
    fields = (pinn, fdm, exact)
    field_min = min(0.0, *(float(np.min(field)) for field in fields))
    field_max = max(float(np.max(field)) for field in fields)
    error_max = max(
        float(np.max(np.abs(pinn - exact))),
        float(np.max(np.abs(fdm - exact))),
        np.finfo(float).eps,
    )
    extent = [float(x[0]), float(x[-1]), float(y[0]), float(y[-1])]
    figure, axes = plt.subplots(1, 5, figsize=(18, 3.8), constrained_layout=True)
    images = []
    for axis, field, title in zip(
        axes[:3], fields, ("PINN", "FDM", "Analytical")
    ):
        images.append(
            axis.imshow(
                field,
                extent=extent,
                origin="lower",
                cmap="inferno",
                vmin=field_min,
                vmax=field_max,
                aspect="auto",
            )
        )
        axis.set_title(title)
        axis.set_xlabel("x")
        axis.set_ylabel("y")
    figure.colorbar(images[0], ax=axes[:3].tolist(), label="Temperature")
    for axis, error, title in (
        (axes[3], np.abs(pinn - exact), "PINN absolute error"),
        (axes[4], np.abs(fdm - exact), "FDM absolute error"),
    ):
        image = axis.imshow(
            error,
            extent=extent,
            origin="lower",
            cmap="viridis",
            vmin=0.0,
            vmax=error_max,
            aspect="auto",
        )
        axis.set_title(title)
        axis.set_xlabel("x")
        figure.colorbar(image, ax=axis, label="Absolute error")
    figure.suptitle(f"2D Heat Equation Comparison at t={time_value:.4g}")
    save_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(save_path, dpi=120)
    plt.close(figure)


def save_error_vs_time_plot(
    times: np.ndarray,
    pinn_relative_errors: np.ndarray,
    fdm_relative_errors: np.ndarray,
    save_path: Path,
) -> None:
    """Plot relative L2 error at every explicit FDM time step."""
    figure, axis = plt.subplots(figsize=(7, 4.5), constrained_layout=True)
    axis.plot(times, pinn_relative_errors * 100.0, label="PINN", linewidth=1.8)
    axis.plot(times, fdm_relative_errors * 100.0, label="FDM", linewidth=1.8)
    axis.set_xlabel("Time")
    axis.set_ylabel("Relative L2 error (%)")
    axis.set_title("PINN and FDM Error Versus Time")
    axis.grid(True, linestyle="--", alpha=0.5)
    axis.legend()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(save_path, dpi=140)
    plt.close(figure)


def compare_run(run_dir: Path, grid_size: int | None = None) -> dict[str, Any]:
    """Compare PINN and FDM predictions against the exact solution."""
    config_path = run_dir / "config.yaml"
    config = load_config(config_path) if config_path.exists() else PINNConfig()
    selected_grid_size = grid_size or config.eval_grid_size
    run_dir.mkdir(parents=True, exist_ok=True)
    model, device, checkpoint_path = load_run_model(run_dir, config)

    fdm_start = time.perf_counter()
    x, y, times, fdm_fields = solve_heat_equation(config, selected_grid_size)
    fdm_runtime = time.perf_counter() - fdm_start
    pinn_fields, pinn_runtime = evaluate_pinn(model, device, x, y, times)

    X, Y = np.meshgrid(x, y)
    exact_start = time.perf_counter()
    exact_fields = np.stack(
        [exact_solution_np(X, Y, float(current_time), config.alpha) for current_time in times]
    )
    exact_runtime = time.perf_counter() - exact_start

    results = []
    for index, current_time in enumerate(times):
        results.append(
            {
                "time": float(current_time),
                "pinn": compute_error_summary(pinn_fields[index], exact_fields[index]),
                "fdm": compute_error_summary(fdm_fields[index], exact_fields[index]),
            }
        )

    summary: dict[str, Any] = {
        "run_dir": str(run_dir.resolve()),
        "checkpoint": checkpoint_path.name,
        "grid_size": selected_grid_size,
        "time_step_count": len(times) - 1,
        "runtime_seconds": {
            "pinn": pinn_runtime,
            "fdm": fdm_runtime,
            "analytical": exact_runtime,
        },
        "time_series": results,
    }
    with (run_dir / "comparison.json").open("w", encoding="utf-8") as output_file:
        json.dump(summary, output_file, indent=2)
    save_comparison_plot(
        x,
        y,
        float(times[-1]),
        pinn_fields[-1],
        fdm_fields[-1],
        exact_fields[-1],
        run_dir / "comparison.png",
    )
    save_error_vs_time_plot(
        times,
        np.asarray([row["pinn"]["rel_l2_error"] for row in results]),
        np.asarray([row["fdm"]["rel_l2_error"] for row in results]),
        run_dir / "error_vs_time.png",
    )
    return summary


def parse_args() -> argparse.Namespace:
    """Parse the comparison CLI options."""
    parser = argparse.ArgumentParser(
        description="Compare a PINN run against an explicit finite-difference solver."
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="Run directory; defaults to the most recently modified results checkpoint",
    )
    parser.add_argument(
        "--grid-size", type=int, default=None, help="Override the configured spatial grid size"
    )
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    selected_run_dir = arguments.run_dir or find_latest_run_dir()
    comparison = compare_run(selected_run_dir, arguments.grid_size)
    print(
        f"Compared {comparison['checkpoint']} in {selected_run_dir}; "
        f"metrics: {selected_run_dir / 'comparison.json'}"
    )
