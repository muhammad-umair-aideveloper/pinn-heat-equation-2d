"""Resumable overnight experiment queue runner for all pending PINN experiments."""

import argparse
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_sweep import SWEEP_SPACE
from src.config import load_config, save_config


def build_queue_items(
    seeds: List[int],
    only: Optional[str] = None,
    output_root: Path = Path("results/queue"),
) -> List[Dict[str, Any]]:
    """Build ordered list of experiment queue items, skipping completed runs."""
    items: List[Dict[str, Any]] = []
    valid_groups = ["sweep", "inverse", "variants", "ablations", "neumann"]
    if only is not None and only not in valid_groups:
        raise ValueError(f"Unknown --only '{only}'. Choose from: {valid_groups}")

    groups = [only] if only is not None else valid_groups

    if "sweep" in groups:
        seen_default = False
        for param in ["width", "collocation", "lr", "depth", "activation"]:
            field_name, values = SWEEP_SPACE[param]
            base_cfg = load_config(Path("configs/default.yaml"))
            default_val = getattr(base_cfg, field_name)
            for val in values:
                if val == default_val:
                    if seen_default:
                        continue
                    seen_default = True
                    tag = "sweep_default"
                    overrides: Dict[str, Any] = {}
                else:
                    tag = f"sweep_{param}_{val}"
                    overrides = {field_name: val}
                for seed in seeds:
                    run_dir = output_root / "sweep" / f"{tag}_seed{seed}"
                    if not (run_dir / "metrics.json").exists():
                        items.append(
                            {
                                "group": "sweep",
                                "tag": f"{tag}_seed{seed}",
                                "config": Path("configs/default.yaml"),
                                "overrides": overrides,
                                "seed": seed,
                                "run_dir": run_dir,
                            }
                        )

    if "inverse" in groups:
        inv_cfg = Path("configs/experiments/inverse.yaml")
        if inv_cfg.exists():
            for seed in seeds:
                run_dir = output_root / "inverse" / f"inverse_seed{seed}"
                if not (run_dir / "metrics.json").exists():
                    items.append(
                        {
                            "group": "inverse",
                            "tag": f"inverse_seed{seed}",
                            "config": inv_cfg,
                            "overrides": {},
                            "seed": seed,
                            "run_dir": run_dir,
                        }
                    )

    if "variants" in groups:
        for variant in ["hard_constraints", "source_term", "multimode_ic"]:
            v_cfg = Path("configs/experiments") / f"{variant}.yaml"
            if v_cfg.exists():
                for seed in seeds:
                    run_dir = output_root / "variants" / f"{variant}_seed{seed}"
                    if not (run_dir / "metrics.json").exists():
                        items.append(
                            {
                                "group": "variants",
                                "tag": f"{variant}_seed{seed}",
                                "config": v_cfg,
                                "overrides": {},
                                "seed": seed,
                                "run_dir": run_dir,
                            }
                        )

    if "ablations" in groups:
        for method in ["baseline", "fourier", "adaptive", "fourier_adaptive", "rar"]:
            a_cfg = Path("configs/experiments") / f"{method}.yaml"
            if a_cfg.exists():
                for seed in seeds:
                    run_dir = output_root / "ablations" / f"{method}_seed{seed}"
                    if not (run_dir / "metrics.json").exists():
                        items.append(
                            {
                                "group": "ablations",
                                "tag": f"{method}_seed{seed}",
                                "config": a_cfg,
                                "overrides": {},
                                "seed": seed,
                                "run_dir": run_dir,
                            }
                        )

    if "neumann" in groups:
        n_cfg = Path("configs/experiments/neumann.yaml")
        if n_cfg.exists():
            for seed in seeds:
                run_dir = output_root / "neumann" / f"neumann_seed{seed}"
                if not (run_dir / "metrics.json").exists():
                    items.append(
                        {
                            "group": "neumann",
                            "tag": f"neumann_seed{seed}",
                            "config": n_cfg,
                            "overrides": {},
                            "seed": seed,
                            "run_dir": run_dir,
                        }
                    )

    return items


def run_queue(
    epochs: int = 2000,
    seeds: Optional[List[int]] = None,
    max_minutes: Optional[float] = None,
    dry_run: bool = False,
    only: Optional[str] = None,
    output_root: Path = Path("results/queue"),
    progress_file: Path = Path("results/progress.txt"),
) -> Tuple[int, int]:
    """Run pending experiments sequentially with time-budget and resume support."""
    if seeds is None:
        seeds = [0]

    items = build_queue_items(seeds=seeds, only=only, output_root=output_root)
    if dry_run:
        counts: Dict[str, int] = {}
        for item in items:
            counts[item["group"]] = counts.get(item["group"], 0) + 1
        print(f"Pending runs: {len(items)} | By group: {counts}")
        for item in items:
            print(f"  [{item['group']}] {item['tag']} -> {item['run_dir']}")
        return len(items), 0

    python_exe = sys.executable
    progress_file.parent.mkdir(parents=True, exist_ok=True)
    start_time = time.time()
    completed = 0

    for item in items:
        if max_minutes is not None and (time.time() - start_time) / 60.0 >= max_minutes:
            print(f"Time budget ({max_minutes} min) reached. Stopping gracefully.")
            break

        run_dir: Path = item["run_dir"]
        run_dir.mkdir(parents=True, exist_ok=True)
        cfg = load_config(item["config"])
        for k, v in item["overrides"].items():
            setattr(cfg, k, v)
        cfg.epochs = epochs
        cfg.seed = item["seed"]
        cfg.results_dir = run_dir
        cfg.model_path = run_dir / "pinn.pt"
        cfg.loss_curve_path = run_dir / "loss_curve.png"
        cfg.metrics_path = run_dir / "metrics.md"
        cfg.gif_path = run_dir / "heat_evolution.gif"

        cfg_file = run_dir / "queue_config.yaml"
        save_config(cfg, cfg_file)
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
            completed += 1
        except subprocess.CalledProcessError as exc:
            status = f"FAIL({exc.returncode})"

        with open(progress_file, "a", encoding="utf-8") as pf:
            pf.write(f"[{item['group']}] {item['tag']} | {status}\n")

    return len(items), completed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run overnight experiment queue.")
    parser.add_argument("--epochs", type=int, default=2000)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--max-minutes", type=float, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--only", type=str, default=None)
    parser.add_argument("--output-root", type=Path, default=Path("results/queue"))
    args = parser.parse_args()
    run_queue(
        epochs=args.epochs,
        seeds=args.seeds,
        max_minutes=args.max_minutes,
        dry_run=args.dry_run,
        only=args.only,
        output_root=args.output_root,
    )
