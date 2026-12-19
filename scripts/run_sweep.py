"""One-at-a-time hyperparameter sweep around configs/default.yaml."""

import argparse
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.config import PINNConfig, load_config, save_config

SWEEP_SPACE: Dict[str, Tuple[str, List[Any]]] = {
    "width": ("hidden_dim", [32, 64, 128]),
    "depth": ("num_hidden_layers", [3, 4, 5]),
    "collocation": ("n_collocation_pde", [2500, 5000, 10000]),
    "lr": ("learning_rate", [0.0003, 0.001, 0.003]),
    "activation": ("activation", ["tanh", "silu", "sin"]),
}


def build_sweep_runs(
    base_cfg: PINNConfig,
    only: Optional[str] = None,
) -> List[Tuple[str, str, Any, PINNConfig]]:
    """Build deduplicated one-at-a-time sweep runs around base_cfg.

    Returns:
        List of (run_tag, param_name, param_value, config) tuples.
    """
    if only is not None and only not in SWEEP_SPACE:
        raise ValueError(f"Unknown --only '{only}'. Choose from: {list(SWEEP_SPACE)}")

    runs: List[Tuple[str, str, Any, PINNConfig]] = []
    default_added = False
    params = [only] if only is not None else list(SWEEP_SPACE.keys())

    for param in params:
        field_name, values = SWEEP_SPACE[param]
        default_val = getattr(base_cfg, field_name)
        for val in values:
            if val == default_val:
                if not default_added:
                    runs.append(("default", "default", "default", load_config(Path("configs/default.yaml"))))
                    default_added = True
                continue
            cfg = load_config(Path("configs/default.yaml"))
            setattr(cfg, field_name, val)
            runs.append((f"{param}_{val}", param, val, cfg))

    return runs


def run_sweep(
    seeds: List[int],
    epochs: Optional[int] = None,
    only: Optional[str] = None,
    output_root: Path = Path("results/sweep"),
    progress_file: Path = Path("results/progress.txt"),
) -> None:
    """Execute one-at-a-time hyperparameter sweep with resume support."""
    base_cfg = load_config(Path("configs/default.yaml"))
    runs = build_sweep_runs(base_cfg, only=only)
    python_exe = sys.executable
    output_root.mkdir(parents=True, exist_ok=True)
    progress_file.parent.mkdir(parents=True, exist_ok=True)

    for tag, param, val, cfg in runs:
        for seed in seeds:
            run_dir = output_root / f"{tag}_seed{seed}"
            metrics_json = run_dir / "metrics.json"
            if metrics_json.exists():
                continue

            run_dir.mkdir(parents=True, exist_ok=True)
            cfg_copy = load_config(Path("configs/default.yaml"))
            if param != "default":
                setattr(cfg_copy, SWEEP_SPACE[param][0], val)
            cfg_copy.seed = seed
            if epochs is not None:
                cfg_copy.epochs = epochs
            cfg_copy.results_dir = run_dir
            cfg_copy.model_path = run_dir / "pinn.pt"
            cfg_copy.loss_curve_path = run_dir / "loss_curve.png"
            cfg_copy.metrics_path = run_dir / "metrics.md"
            cfg_copy.gif_path = run_dir / "heat_evolution.gif"

            cfg_file = run_dir / "sweep_config.yaml"
            save_config(cfg_copy, cfg_file)
            log_path = run_dir / "run.log"

            try:
                with open(log_path, "w", encoding="utf-8") as lf:
                    subprocess.run(
                        [python_exe, "src/train.py", "--config", str(cfg_file)],
                        stdout=lf,
                        stderr=subprocess.STDOUT,
                        check=True,
                    )
                    subprocess.run(
                        [python_exe, "src/evaluate.py", "--run-dir", str(run_dir)],
                        stdout=lf,
                        stderr=subprocess.STDOUT,
                        check=True,
                    )
                status = "OK"
            except subprocess.CalledProcessError as exc:
                status = f"FAIL({exc.returncode})"

            with open(progress_file, "a", encoding="utf-8") as pf:
                pf.write(f"{tag}_seed{seed} | {status}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run one-at-a-time hyperparameter sweep.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1], help="Random seeds")
    parser.add_argument("--epochs", type=int, default=None, help="Override training epochs")
    parser.add_argument("--only", type=str, default=None, help="Sweep only one parameter")
    parser.add_argument("--output-root", type=Path, default=Path("results/sweep"))
    args = parser.parse_args()
    run_sweep(seeds=args.seeds, epochs=args.epochs, only=args.only, output_root=args.output_root)
