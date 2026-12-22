"""Benchmark PINN forward pass vs 2D explicit FDM solve across grid sizes."""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.baselines.fdm import solve_heat_fdm
from src.config import PINNConfig, load_config
from src.model import build_model
from src.utils import load_checkpoint


def benchmark_inference(
    run_dir: Path,
    grid_sizes: List[int],
    repeats: int = 5,
    t_eval: float = 0.5,
) -> Dict[str, Any]:
    """Measure median wall-clock time of PINN forward pass vs FDM solve."""
    cfg_path = run_dir / "config.yaml"
    cfg: PINNConfig = load_config(cfg_path) if cfg_path.exists() else PINNConfig()
    ckpt_path = run_dir / "best_pinn.pt"
    if not ckpt_path.exists():
        ckpt_path = run_dir / "pinn.pt"
    ckpt = load_checkpoint(ckpt_path, torch.device("cpu"))
    model = build_model(cfg)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    results: List[Dict[str, Any]] = []
    for n in grid_sizes:
        xs = np.linspace(cfg.x_min, cfg.x_max, n)
        ys = np.linspace(cfg.y_min, cfg.y_max, n)
        X, Y = np.meshgrid(xs, ys)
        xf = torch.from_numpy(X.flatten().astype(np.float32)).unsqueeze(1)
        yf = torch.from_numpy(Y.flatten().astype(np.float32)).unsqueeze(1)
        tf = torch.full_like(xf, t_eval)
        xyt = torch.cat([xf, yf, tf], dim=1)

        pinn_times: List[float] = []
        with torch.no_grad():
            for _ in range(repeats):
                t0 = time.perf_counter()
                _ = model(xyt)
                pinn_times.append(time.perf_counter() - t0)

        fdm_times: List[float] = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            _ = solve_heat_fdm(nx=n, ny=n, alpha=cfg.alpha, t_end=t_eval)
            fdm_times.append(time.perf_counter() - t0)

        results.append(
            {
                "grid_size": n,
                "pinn_median_s": float(np.median(pinn_times)),
                "fdm_median_s": float(np.median(fdm_times)),
                "repeats": repeats,
                "t_eval": t_eval,
            }
        )

    payload: Dict[str, Any] = {
        "run_dir": str(run_dir),
        "device": "cpu",
        "results": results,
    }
    out_path = run_dir / "benchmark.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark PINN inference vs FDM solve.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--grid-sizes", type=int, nargs="+", default=[20, 40, 60])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--t-eval", type=float, default=0.5)
    args = parser.parse_args()
    data = benchmark_inference(
        args.run_dir, grid_sizes=args.grid_sizes, repeats=args.repeats, t_eval=args.t_eval
    )
    print(f"Saved benchmark.json with {len(data['results'])} grid sizes.")
