"""Run controlled ablation experiments sequentially across multiple seeds."""

import argparse
import subprocess
import sys
from pathlib import Path
from typing import List

REPO_ROOT = Path(__file__).resolve().parent.parent
METHODS = ["baseline", "fourier", "adaptive", "fourier_adaptive"]


def run_all_experiments(
    seeds: List[int],
    epochs: int | None = None,
    output_root: Path = Path("results/ablations"),
    methods: List[str] | None = None,
) -> None:
    """Run train.py and evaluate.py for each method and seed, logging to files."""
    python_exe = sys.executable
    output_root.mkdir(parents=True, exist_ok=True)
    selected_methods = METHODS if methods is None else methods
    unknown_methods = set(selected_methods) - set(METHODS)
    if unknown_methods:
        raise ValueError(f"Unknown experiment methods: {', '.join(sorted(unknown_methods))}")

    for method in selected_methods:
        cfg_path = Path("configs/experiments") / f"{method}.yaml"
        for seed in seeds:
            run_dir = output_root / f"{method}_seed{seed}"
            run_dir.mkdir(parents=True, exist_ok=True)
            log_path = run_dir / "run.log"

            cmd = [
                python_exe,
                "src/train.py",
                "--config",
                str(cfg_path),
                "--seed",
                str(seed),
            ]
            if epochs is not None:
                cmd.extend(["--epochs", str(epochs)])

            # Run training with output redirected to run.log
            with open(log_path, "w", encoding="utf-8") as log_file:
                env_cmd = [
                    python_exe,
                    "-c",
                    (
                        "from pathlib import Path; import sys; "
                        "from src.train import build_config_from_args, parse_args, train_pinn; "
                        f"sys.argv = {cmd[1:]!r}; "
                        "cfg = build_config_from_args(parse_args()); "
                        f"rd = Path({str(run_dir)!r}); "
                        "cfg.results_dir = rd; cfg.model_path = rd/'pinn.pt'; "
                        "cfg.loss_curve_path = rd/'loss_curve.png'; "
                        "cfg.metrics_path = rd/'metrics.md'; "
                        "cfg.gif_path = rd/'heat_evolution.gif'; "
                        "train_pinn(cfg)"
                    ),
                ]
                subprocess.run(env_cmd, stdout=log_file, stderr=subprocess.STDOUT, check=True)

            # Run evaluation on the run_dir
            eval_cmd = [python_exe, "src/evaluate.py", "--run-dir", str(run_dir)]
            with open(log_path, "a", encoding="utf-8") as log_file:
                subprocess.run(eval_cmd, stdout=log_file, stderr=subprocess.STDOUT, check=True)

            print(f"Completed: {method} (seed={seed}) -> {run_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run PINN ablation experiments.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help="Random seeds")
    parser.add_argument("--epochs", type=int, default=None, help="Optional epoch override")
    parser.add_argument(
        "--output-root", type=Path, default=Path("results/ablations"), help="Output root dir"
    )
    parser.add_argument(
        "--only", nargs="+", choices=METHODS, default=None, help="Methods to run"
    )
    args = parser.parse_args()
    run_all_experiments(
        seeds=args.seeds,
        epochs=args.epochs,
        output_root=args.output_root,
        methods=args.only,
    )
