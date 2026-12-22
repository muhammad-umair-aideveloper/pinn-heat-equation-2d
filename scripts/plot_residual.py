"""Plot heatmaps of |PDE residual| on spatial slices at several times."""

import argparse
import sys
from pathlib import Path
from typing import List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import PINNConfig, load_config
from src.model import build_model
from src.utils import load_checkpoint


def plot_residual_slices(
    run_dir: Path,
    times: Optional[List[float]] = None,
    n_grid: int = 50,
    extra_output: Optional[Path] = None,
) -> Path:
    """Compute and plot |PDE residual| heatmaps at given time slices."""
    if times is None:
        times = [0.0, 0.25, 0.5, 1.0]

    cfg_path = run_dir / "config.yaml"
    cfg: PINNConfig = load_config(cfg_path) if cfg_path.exists() else PINNConfig()
    ckpt_path = run_dir / "best_pinn.pt"
    if not ckpt_path.exists():
        ckpt_path = run_dir / "pinn.pt"
    ckpt = load_checkpoint(ckpt_path, torch.device("cpu"))
    model = build_model(cfg)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    xs = np.linspace(cfg.x_min, cfg.x_max, n_grid)
    ys = np.linspace(cfg.y_min, cfg.y_max, n_grid)
    X, Y = np.meshgrid(xs, ys)

    fig, axes = plt.subplots(1, len(times), figsize=(4 * len(times), 3.6), dpi=130)
    if len(times) == 1:
        axes = [axes]

    for ax, t_val in zip(axes, times):
        x = torch.tensor(X.flatten(), dtype=torch.float32, requires_grad=True).unsqueeze(1)
        y = torch.tensor(Y.flatten(), dtype=torch.float32, requires_grad=True).unsqueeze(1)
        t = torch.full_like(x, float(t_val), requires_grad=True)
        T = model(torch.cat([x, y, t], dim=1))
        ones = torch.ones_like(T)
        T_x, T_y, T_t = torch.autograd.grad(T, (x, y, t), grad_outputs=ones, create_graph=True)
        T_xx = torch.autograd.grad(T_x, x, grad_outputs=torch.ones_like(T_x), create_graph=False)[0]
        T_yy = torch.autograd.grad(T_y, y, grad_outputs=torch.ones_like(T_y), create_graph=False)[0]
        res = (T_t - cfg.alpha * (T_xx + T_yy)).detach().abs().numpy().reshape(n_grid, n_grid)

        im = ax.imshow(
            res,
            extent=[cfg.x_min, cfg.x_max, cfg.y_min, cfg.y_max],
            origin="lower",
            cmap="magma",
        )
        ax.set_title(f"|Residual| at t={t_val:.2f}")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.tight_layout()
    out_path = run_dir / "residual_slices.png"
    plt.savefig(out_path, dpi=130)
    if extra_output is not None:
        extra_output.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(extra_output, dpi=130)
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot |PDE residual| slices for a run dir.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--times", type=float, nargs="+", default=[0.0, 0.25, 0.5, 1.0])
    parser.add_argument("--n-grid", type=int, default=50)
    parser.add_argument("--figures-out", type=Path, default=None)
    args = parser.parse_args()
    out = plot_residual_slices(
        args.run_dir, times=args.times, n_grid=args.n_grid, extra_output=args.figures_out
    )
    print(f"Saved residual slices to {out}")
