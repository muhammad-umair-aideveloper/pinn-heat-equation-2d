"""Run controlled ablation experiments sequentially across multiple seeds."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import List

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import load_config

METHODS = [
    "baseline",
    "fourier",
    "adaptive",
    "fourier_adaptive",
    "rar",
    "hard_constraints",
    "source_term",
    "multimode_ic",
]


def run_all_experiments(
    seeds: List[int],
    epochs: int | None = None,
    output_root: Path = Path("results/ablations"),
    methods: List[str] | None = None,
    n_pde: int | None = None,
) -> None:
    """Run train.py and evaluate.py for each method and seed, logging to files."""
    python_exe = sys.executable
    output_root.mkdir(parents=True, exist_ok=True)
    selected_methods = METHODS if methods is None else methods
    unknown_methods = set(selected_methods) - set(METHODS)
    if unknown_methods:
        raise ValueError(f"Unknown experiment methods: {', '.join(sorted(unknown_methods))}")
    progress_path = output_root.parent / "progress.txt"

    for method in selected_methods:
        cfg_path = Path("configs/experiments") / f"{method}.yaml"
        configured = load_config(cfg_path)
        expected_epochs = configured.epochs if epochs is None else epochs
        expected_n_pde = configured.n_collocation_pde if n_pde is None else n_pde
        for seed in seeds:
            run_dir = output_root / f"{method}_seed{seed}"
            metrics_path = run_dir / "metrics.json"
            if metrics_path.exists():
                with open(metrics_path, "r", encoding="utf-8") as metrics_file:
                    metrics = json.load(metrics_file)
                if (
                    metrics.get("seed") == seed
                    and metrics.get("epochs") == expected_epochs
                    and metrics.get("n_collocation_pde") == expected_n_pde
                    and "mean_rel_l2_pct" in metrics
                    and "max_abs_error" in metrics
                ):
                    _append_progress(
                        progress_path,
                        f"SKIP {method} seed={seed}: matching metrics.json exists",
                    )
                    print(f"Skipped: {method} (seed={seed}) -> matching completed metrics")
                    continue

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
            if n_pde is not None:
                cmd.extend(["--n-pde", str(n_pde)])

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
            eval_cmd = [python_exe, "src/evaluate.py", "--run-dir", str(run_dir)]
            try:
                with open(log_path, "w", encoding="utf-8") as log_file:
                    subprocess.run(
                        env_cmd, stdout=log_file, stderr=subprocess.STDOUT, check=True
                    )
                    subprocess.run(
                        eval_cmd, stdout=log_file, stderr=subprocess.STDOUT, check=True
                    )
            except subprocess.CalledProcessError as error:
                _append_progress(
                    progress_path,
                    f"FAIL {method} seed={seed}: exit={error.returncode}; see {log_path}",
                )
                print(f"Failed: {method} (seed={seed}); see {log_path}")
                continue

            _append_progress(progress_path, f"DONE {method} seed={seed}: {run_dir}")
            print(f"Completed: {method} (seed={seed}) -> {run_dir}")


def _append_progress(path: Path, message: str) -> None:
    """Append one run status message to the progress log."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as progress_file:
        progress_file.write(f"{message}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run PINN ablation experiments.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help="Random seeds")
    parser.add_argument("--epochs", type=int, default=None, help="Optional epoch override")
    parser.add_argument("--n-pde", type=int, default=None, help="Optional PDE-point override")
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
        n_pde=args.n_pde,
    )
