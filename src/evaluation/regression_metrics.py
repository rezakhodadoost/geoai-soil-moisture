"""
Continuous regression metrics for soil moisture estimation.
Includes standard NASA SMAP metrics: RMSE, ubRMSE, Bias, MAE, R, and KGE.
"""

from typing import Dict
import numpy as np
from scipy.stats import pearsonr


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Compute comprehensive hydrological and regression performance metrics.
    """
    y_t = np.asarray(y_true).ravel()
    y_p = np.asarray(y_pred).ravel()

    # Drop NaNs
    valid = (~np.isnan(y_t)) & (~np.isnan(y_p))
    y_t = y_t[valid]
    y_p = y_p[valid]

    if len(y_t) == 0:
        raise ValueError("No valid overlapping points found between y_true and y_pred.")

    # 1. Bias (Mean Error)
    bias = float(np.mean(y_p - y_t))

    # 2. MAE
    mae = float(np.mean(np.abs(y_p - y_t)))

    # 3. RMSE
    rmse = float(np.sqrt(np.mean((y_p - y_t) ** 2)))

    # 4. ubRMSE (Unbiased RMSE - NASA Gold Standard)
    # ubRMSE = sqrt(RMSE^2 - Bias^2)
    ub_variance = rmse**2 - bias**2
    ub_rmse = float(np.sqrt(max(0.0, ub_variance)))

    # 5. Pearson Correlation (r)
    if np.std(y_t) > 1e-7 and np.std(y_p) > 1e-7:
        r, _ = pearsonr(y_t, y_p)
    else:
        r = 0.0

    # 6. Kling-Gupta Efficiency (KGE)
    # KGE = 1 - sqrt((r - 1)^2 + (alpha - 1)^2 + (beta - 1)^2)
    # alpha = std(pred) / std(true), beta = mean(pred) / mean(true)
    std_t = np.std(y_t)
    std_p = np.std(y_p)
    mean_t = np.mean(y_t)
    mean_p = np.mean(y_p)

    alpha = std_p / (std_t + 1e-7)
    beta = mean_p / (mean_t + 1e-7)
    kge = float(1.0 - np.sqrt((r - 1.0) ** 2 + (alpha - 1.0) ** 2 + (beta - 1.0) ** 2))

    return {
        "rmse": round(rmse, 4),
        "ub_rmse": round(ub_rmse, 4),
        "mae": round(mae, 4),
        "bias": round(bias, 4),
        "pearson_r": round(float(r), 4),
        "kge": round(kge, 4),
    }
