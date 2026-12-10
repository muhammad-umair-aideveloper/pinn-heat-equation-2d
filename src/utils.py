"""Utility helpers for reproducibility and logging."""

import logging
import random
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch


def get_logger(name: str = "pinn") -> logging.Logger:
    """Create or retrieve a configured console logger.

    Args:
        name: Logger name.

    Returns:
        Configured logging.Logger instance.
    """
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%H:%M:%S")
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger


def set_global_seed(seed: int) -> None:
    """Set random seeds across Python, NumPy, and PyTorch for reproducibility.

    Args:
        seed: Non-negative integer seed value.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_checkpoint(checkpoint_path: Path, device: torch.device) -> Dict[str, Any]:
    """Load a saved PINN checkpoint dictionary from disk.

    Args:
        checkpoint_path: Path to the .pt checkpoint file.
        device: Target torch device for mapping tensors.

    Returns:
        Dictionary containing 'model_state_dict' and training metadata.
    """
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found at {checkpoint_path}")
    return torch.load(checkpoint_path, map_location=device, weights_only=False)
