"""Error metrics module for evaluating PINN predictions against analytical solutions."""

from typing import Dict

import numpy as np


def compute_relative_l2_error(pred: np.ndarray, exact: np.ndarray) -> float:
    """Compute the relative L2 norm error: ||pred - exact||_2 / ||exact||_2.

    Args:
        pred: Predicted temperature array.
        exact: Exact analytical temperature array of matching shape.

    Returns:
        Relative L2 error as a float (0.0 if both arrays are zero).
    """
    diff_norm = float(np.linalg.norm(pred - exact))
    exact_norm = float(np.linalg.norm(exact))
    if exact_norm == 0.0:
        return diff_norm
    return diff_norm / exact_norm


def compute_max_abs_error(pred: np.ndarray, exact: np.ndarray) -> float:
    """Compute the maximum absolute pointwise error: max(|pred - exact|).

    Args:
        pred: Predicted temperature array.
        exact: Exact analytical temperature array of matching shape.

    Returns:
        Maximum absolute error as a float.
    """
    return float(np.max(np.abs(pred - exact)))


def compute_error_summary(pred: np.ndarray, exact: np.ndarray) -> Dict[str, float]:
    """Compute a summary dictionary of error metrics between prediction and exact solution.

    Args:
        pred: Predicted temperature array.
        exact: Exact analytical temperature array of matching shape.

    Returns:
        Dictionary with 'rel_l2_error', 'rel_l2_error_pct', 'max_abs_error', 'mean_abs_error'.
    """
    rel_l2 = compute_relative_l2_error(pred, exact)
    diff = np.abs(pred - exact)
    return {
        "rel_l2_error": rel_l2,
        "rel_l2_error_pct": rel_l2 * 100.0,
        "max_abs_error": float(np.max(diff)),
        "mean_abs_error": float(np.mean(diff)),
    }
