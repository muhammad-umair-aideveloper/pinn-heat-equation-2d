"""Training script for 2D Heat Equation Physics-Informed Neural Network (PINN).

Features:
- Adam optimizer with learning rate scheduler.
- Dynamic resampling of collocation points every epoch.
- Periodic logging of individual loss terms (PDE residual, IC, BC, Total).
- Checkpointing model weights to results/pinn.pt.
- Generating training loss convergence curve to results/loss_curve.png.
"""

import argparse
import csv
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.optim as optim

# Ensure project root is in sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import PINNConfig, load_config, save_config
from src.metrics import compute_relative_l2_error
from src.model import build_model
from src.physics_loss import compute_total_loss, sample_collocation_points
from src.sampling import (
    merge_adaptive_points,
    sample_uniform_points,
    select_top_residual_points,
)
from src.utils import get_logger, resolve_device, set_global_seed
from src.visualize import exact_solution_np, plot_loss_curve

logger = get_logger("pinn.train")


def build_scheduler(
    optimizer: optim.Optimizer, config: PINNConfig
) -> Optional[optim.lr_scheduler.LRScheduler]:
    """Build an LR scheduler from config.scheduler (none, cosine, step, exponential)."""
    name = config.scheduler.lower()
    if name == "none":
        return None
    if name == "cosine":
        return optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=config.epochs, eta_min=1e-5
        )
    if name == "step":
        return optim.lr_scheduler.StepLR(optimizer, step_size=max(config.epochs // 4, 1), gamma=0.5)
    if name == "exponential":
        return optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.999)
    raise ValueError(f"Unknown scheduler '{config.scheduler}'. Use none|cosine|step|exponential.")


def train_pinn(config: PINNConfig) -> Dict[str, List[float]]:
    """Train the PINN model according to the provided configuration.

    Args:
        config: Dataclass instance containing all hyperparameters.

    Returns:
        Dictionary containing recorded loss history per logged interval.
    """
    # 1. Reproducibility
    device = resolve_device(config.device)
    config.device = str(device)
    if device.type == "cpu":
        torch.set_num_threads(os.cpu_count() or 4)
    set_global_seed(config.seed)
    logger.info("Starting training on device: %s with random seed: %d", device, config.seed)
    logger.info(
        "Hyperparameters: %d epochs, lr=%s, alpha=%s, n_collocation_pde=%d",
        config.epochs,
        config.learning_rate,
        config.alpha,
        config.n_collocation_pde,
    )

    # 2. Instantiate Model and Optimizer
    model = build_model(config).to(device)

    optimizer = optim.Adam(model.parameters(), lr=config.learning_rate)
    scheduler = build_scheduler(optimizer, config)

    loss_history: Dict[str, List[float]] = {
        "epochs": [],
        "loss_total": [],
        "loss_pde": [],
        "loss_ic": [],
        "loss_bc": [],
    }

    start_time = time.time()
    best_loss = float("inf")
    best_model_path = config.results_dir / "best_pinn.pt"
    config.results_dir.mkdir(parents=True, exist_ok=True)
    adaptive_config = config.sampling.adaptive
    adaptive_points: torch.Tensor | None = None

    # 3. Main Optimization Loop
    for epoch in range(1, config.epochs + 1):
        model.train()
        optimizer.zero_grad()

        # Resample collocation points fresh every epoch
        x_pde, y_pde, t_pde, ic_pts, bc_pts = sample_collocation_points(config, device)
        if adaptive_config.enabled:
            xyt_pde = torch.cat((x_pde, y_pde, t_pde), dim=1)
            xyt_pde = merge_adaptive_points(
                xyt_pde,
                adaptive_points,
                adaptive_config.max_points,
            )
            x_pde = xyt_pde[:, 0:1].detach().requires_grad_(True)
            y_pde = xyt_pde[:, 1:2].detach().requires_grad_(True)
            t_pde = xyt_pde[:, 2:3].detach().requires_grad_(True)

        # Compute multi-term physics loss
        total_loss, loss_dict = compute_total_loss(
            model=model,
            x_pde=x_pde,
            y_pde=y_pde,
            t_pde=t_pde,
            ic_pts=ic_pts,
            bc_pts=bc_pts,
            config=config,
        )

        # Backpropagation
        total_loss.backward()
        optimizer.step()
        if scheduler is not None:
            scheduler.step()

        if (
            adaptive_config.enabled
            and epoch % adaptive_config.period == 0
            and epoch < config.epochs
        ):
            candidates = sample_uniform_points(
                config, adaptive_config.num_candidates, device
            )
            new_points = select_top_residual_points(
                model,
                candidates,
                config.alpha,
                adaptive_config.num_add,
            )
            if adaptive_points is None:
                adaptive_points = new_points
            else:
                adaptive_points = torch.cat((adaptive_points, new_points), dim=0)[
                    -adaptive_config.max_points :
                ]
            logger.info(
                "RAR retained %d adaptive points after epoch %d",
                adaptive_points.shape[0],
                epoch,
            )

        if loss_dict["loss_total"] < best_loss:
            best_loss = loss_dict["loss_total"]
            torch.save(
                {"model_state_dict": model.state_dict(), "config": config, "best_loss": best_loss},
                best_model_path,
            )

        # Periodic logging
        if epoch == 1 or epoch % config.log_frequency == 0 or epoch == config.epochs:
            loss_history["epochs"].append(epoch)
            loss_history["loss_total"].append(loss_dict["loss_total"])
            loss_history["loss_pde"].append(loss_dict["loss_pde"])
            loss_history["loss_ic"].append(loss_dict["loss_ic"])
            loss_history["loss_bc"].append(loss_dict["loss_bc"])
            if config.eval_every > 0:
                if "rel_l2_pct" not in loss_history:
                    loss_history["rel_l2_pct"] = []
                if epoch == 1 or epoch % config.eval_every == 0 or epoch == config.epochs:
                    import numpy as np

                    model.eval()
                    n_g = min(config.eval_grid_size, 25)
                    xs = np.linspace(config.x_min, config.x_max, n_g)
                    ys = np.linspace(config.y_min, config.y_max, n_g)
                    Xg, Yg = np.meshgrid(xs, ys)
                    xf = torch.from_numpy(Xg.flatten().astype(np.float32)).unsqueeze(1).to(device)
                    yf = torch.from_numpy(Yg.flatten().astype(np.float32)).unsqueeze(1).to(device)
                    errs = []
                    with torch.no_grad():
                        for tv in config.eval_times:
                            tf = torch.full_like(xf, float(tv))
                            pts = torch.cat([xf, yf, tf], dim=1)
                            pred = model(pts).cpu().numpy().reshape(n_g, n_g)
                            exact = exact_solution_np(Xg, Yg, tv, config.alpha)
                            errs.append(compute_relative_l2_error(pred, exact) * 100.0)
                    loss_history["rel_l2_pct"].append(float(np.mean(errs)))
                    model.train()
                else:
                    loss_history["rel_l2_pct"].append(float("nan"))

            current_lr = optimizer.param_groups[0]["lr"]
            elapsed = time.time() - start_time
            logger.info(
                "[Epoch %5d/%5d] Total: %.6f | PDE: %.6f | IC: %.6f | "
                "BC: %.6f | lr: %.2e | Time: %.1fs",
                epoch,
                config.epochs,
                loss_dict["loss_total"],
                loss_dict["loss_pde"],
                loss_dict["loss_ic"],
                loss_dict["loss_bc"],
                current_lr,
                elapsed,
            )

    if config.lbfgs_enabled:
        logger.info(
            "Starting L-BFGS fine-tuning (max_iter=%d, lr=%s)",
            config.lbfgs_max_iter,
            config.lbfgs_lr,
        )
        x_pde_l, y_pde_l, t_pde_l, ic_pts_l, bc_pts_l = sample_collocation_points(config, device)
        lbfgs_opt = optim.LBFGS(
            model.parameters(),
            lr=config.lbfgs_lr,
            max_iter=config.lbfgs_max_iter,
            history_size=50,
            line_search_fn="strong_wolfe",
        )
        lbfgs_step = [0]

        def closure() -> torch.Tensor:
            lbfgs_opt.zero_grad()
            tot_l, l_dict = compute_total_loss(
                model=model,
                x_pde=x_pde_l,
                y_pde=y_pde_l,
                t_pde=t_pde_l,
                ic_pts=ic_pts_l,
                bc_pts=bc_pts_l,
                config=config,
            )
            tot_l.backward()
            lbfgs_step[0] += 1
            if lbfgs_step[0] == 1 or lbfgs_step[0] % config.log_frequency == 0:
                loss_history["epochs"].append(config.epochs + lbfgs_step[0])
                loss_history["loss_total"].append(l_dict["loss_total"])
                loss_history["loss_pde"].append(l_dict["loss_pde"])
                loss_history["loss_ic"].append(l_dict["loss_ic"])
                loss_history["loss_bc"].append(l_dict["loss_bc"])
            return tot_l

        lbfgs_opt.step(closure)
        _, final_l_dict = compute_total_loss(
            model=model,
            x_pde=x_pde_l,
            y_pde=y_pde_l,
            t_pde=t_pde_l,
            ic_pts=ic_pts_l,
            bc_pts=bc_pts_l,
            config=config,
        )
        if final_l_dict["loss_total"] < best_loss:
            best_loss = final_l_dict["loss_total"]
            torch.save(
                {"model_state_dict": model.state_dict(), "config": config, "best_loss": best_loss},
                best_model_path,
            )

    total_training_time = time.time() - start_time
    logger.info("Training completed in %.2f seconds.", total_training_time)

    # 4. Save Model Checkpoint
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": config,
            "final_losses": {
                k: loss_history[k][-1] for k in ["loss_total", "loss_pde", "loss_ic", "loss_bc"]
            },
            "training_time_seconds": total_training_time,
        },
        config.model_path,
    )
    logger.info("Model saved to: %s", config.model_path)

    # 5. Plot Loss Curves & Save Config/Metrics Snapshot
    plot_loss_curve(loss_history, config.loss_curve_path)
    save_config(config, config.results_dir / "config.yaml")

    history_csv_path = config.results_dir / "history.csv"
    has_l2 = config.eval_every > 0 and "rel_l2_pct" in loss_history
    with open(history_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        header = ["epoch", "loss_total", "loss_pde", "loss_ic", "loss_bc"]
        if has_l2:
            header.append("rel_l2_pct")
        writer.writerow(header)
        for i in range(len(loss_history["epochs"])):
            row = [
                loss_history["epochs"][i],
                loss_history["loss_total"][i],
                loss_history["loss_pde"][i],
                loss_history["loss_ic"][i],
                loss_history["loss_bc"][i],
            ]
            if has_l2:
                val = loss_history["rel_l2_pct"][i] if i < len(loss_history["rel_l2_pct"]) else ""
                row.append(val)
            writer.writerow(row)
    metrics_json_path = config.results_dir / "metrics.json"
    with open(metrics_json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "final_losses": {
                    k: loss_history[k][-1]
                    for k in ["loss_total", "loss_pde", "loss_ic", "loss_bc"]
                },
                "training_time_seconds": total_training_time,
                "num_parameters": sum(p.numel() for p in model.parameters()),
                "device": str(device),
                "epochs": config.epochs,
                "seed": config.seed,
                "n_collocation_pde": config.n_collocation_pde,
            },
            f,
            indent=2,
        )
    logger.info("Saved config.yaml and metrics.json to: %s", config.results_dir)

    return loss_history


def parse_args() -> argparse.Namespace:
    """Parse command line arguments for PINN training."""
    parser = argparse.ArgumentParser(description="Train 2D Heat Equation PINN.")
    parser.add_argument(
        "--config", type=Path, default=None, help="Path to YAML config file"
    )
    parser.add_argument("--epochs", type=int, default=None, help="Override training epochs")
    parser.add_argument("--lr", type=float, default=None, help="Override initial learning rate")
    parser.add_argument(
        "--n-pde", type=int, default=None, help="Override interior collocation points"
    )
    parser.add_argument("--log-freq", type=int, default=None, help="Override logging frequency")
    parser.add_argument("--seed", type=int, default=None, help="Override random seed")
    parser.add_argument(
        "--run-name", type=str, default=None, help="Optional run name for versioned output dir"
    )
    return parser.parse_args()


def resolve_run_dir(config: PINNConfig, run_name: Optional[str]) -> PINNConfig:
    """Create a versioned run directory results/<timestamp>_<run_name>/ when run_name is given."""
    if not run_name:
        return config
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = config.results_dir / f"{timestamp}_{run_name}"
    run_dir.mkdir(parents=True, exist_ok=True)
    config.results_dir = run_dir
    config.model_path = run_dir / "pinn.pt"
    config.loss_curve_path = run_dir / "loss_curve.png"
    config.metrics_path = run_dir / "metrics.md"
    config.gif_path = run_dir / "heat_evolution.gif"
    return config


def build_config_from_args(args: argparse.Namespace) -> PINNConfig:
    """Load YAML/default config and apply CLI overrides."""
    cfg = load_config(args.config)
    if args.epochs is not None:
        cfg.epochs = args.epochs
    if args.lr is not None:
        cfg.learning_rate = args.lr
    if args.n_pde is not None:
        cfg.n_collocation_pde = args.n_pde
    if args.log_freq is not None:
        cfg.log_frequency = args.log_freq
    if args.seed is not None:
        cfg.seed = args.seed
    cfg.validate()
    return resolve_run_dir(cfg, args.run_name)


if __name__ == "__main__":
    args = parse_args()
    cfg = build_config_from_args(args)
    train_pinn(cfg)
