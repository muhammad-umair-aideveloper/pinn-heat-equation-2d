"""Utility helpers for reproducibility and environment setup."""

import random

import numpy as np
import torch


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
