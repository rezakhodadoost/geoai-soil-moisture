"""
Uncertainty quantification metrics for conformal prediction intervals.
"""

from typing import Dict
import numpy as np


def compute_uncertainty_metrics(
    y_true: np.ndarray,
    lower_bound: np.ndarray,
    upper_bound: np.ndarray,
    target_coverage: float = 0.90,
) -> Dict[str, float]:
    """
    Evaluate prediction intervals using empirical coverage (PICP) and interval width (MPIW).
    """
    y_t = np.asarray(y_true).ravel()
    lb = np.asarray(lower_bound).ravel()
    ub = np.asarray(upper_bound).ravel()

    valid = (~np.isnan(y_t)) & (~np.isnan(lb)) & (~np.isnan(ub))
    y_t, lb, ub = y_t[valid], lb[valid], ub[valid]

    # Prediction Interval Coverage Probability (PICP)
    inside = (y_t >= lb) & (y_t <= ub)
    picp = float(np.mean(inside))

    # Mean Prediction Interval Width (MPIW)
    widths = ub - lb
    mpiw = float(np.mean(widths))

    return {
        "target_coverage": target_coverage,
        "empirical_picp": round(picp, 4),
        "coverage_gap": round(abs(picp - target_coverage), 4),
        "mpiw": round(mpiw, 4),
    }
