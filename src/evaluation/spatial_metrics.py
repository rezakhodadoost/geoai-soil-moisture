"""
Spatial segmentation and extreme event metrics for soil moisture evaluation.
Implements Dice coefficient, IoU, and Critical Success Index (CSI).
"""

from typing import Dict, Tuple, Union
import numpy as np


def binarize_soil_moisture(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    threshold: Union[float, None] = None,
    percentile: float = 10.0,
    event_type: str = "drought",
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Binarize continuous soil moisture fields based on an absolute threshold or percentile.

    Parameters:
    ----------
    y_true : np.ndarray
        Ground-truth soil moisture array.
    y_pred : np.ndarray
        Predicted soil moisture array.
    threshold : float or None
        Fixed threshold (e.g., wilting point m^3/m^3). If None, percentile is used.
    percentile : float
        Percentile of true values to define the threshold (default: 10th percentile for drought).
    event_type : str
        'drought' for values <= threshold, 'saturation' for values >= threshold.

    Returns:
    -------
    y_true_bin : np.ndarray (bool)
    y_pred_bin : np.ndarray (bool)
    cutoff : float
    """
    y_t = np.asarray(y_true).ravel()
    y_p = np.asarray(y_pred).ravel()

    # Drop NaNs
    valid_mask = (~np.isnan(y_t)) & (~np.isnan(y_p))
    y_t = y_t[valid_mask]
    y_p = y_p[valid_mask]

    if threshold is None:
        cutoff = float(np.percentile(y_t, percentile))
    else:
        cutoff = float(threshold)

    if event_type == "drought":
        y_true_bin = y_t <= cutoff
        y_pred_bin = y_p <= cutoff
    elif event_type == "saturation":
        y_true_bin = y_t >= cutoff
        y_pred_bin = y_p >= cutoff
    else:
        raise ValueError("event_type must be either 'drought' or 'saturation'")

    return y_true_bin, y_pred_bin, cutoff


def dice_coefficient(y_true_bin: np.ndarray, y_pred_bin: np.ndarray, smooth: float = 1e-6) -> float:
    """
    Compute Sørensen–Dice Coefficient (equivalent to F1-Score).
    Dice = 2 * |A ∩ B| / (|A| + |B|)
    """
    intersection = np.sum(y_true_bin & y_pred_bin)
    cardinality_sum = np.sum(y_true_bin) + np.sum(y_pred_bin)

    if cardinality_sum == 0:
        return 1.0  # Perfect score if no events exist in either ground truth or prediction

    return float((2.0 * intersection + smooth) / (cardinality_sum + smooth))


def intersection_over_union(y_true_bin: np.ndarray, y_pred_bin: np.ndarray, smooth: float = 1e-6) -> float:
    """
    Compute Spatial IoU (Jaccard Index).
    IoU = |A ∩ B| / |A ∪ B|
    """
    intersection = np.sum(y_true_bin & y_pred_bin)
    union = np.sum(y_true_bin | y_pred_bin)

    if union == 0:
        return 1.0

    return float((intersection + smooth) / (union + smooth))


def critical_success_index(y_true_bin: np.ndarray, y_pred_bin: np.ndarray) -> float:
    """
    Compute Critical Success Index (CSI / Threat Score) standard in earth science.
    CSI = Hits / (Hits + Misses + False Alarms)
    """
    hits = np.sum(y_true_bin & y_pred_bin)
    misses = np.sum(y_true_bin & (~y_pred_bin))
    false_alarms = np.sum((~y_true_bin) & y_pred_bin)

    denom = hits + misses + false_alarms
    if denom == 0:
        return 1.0

    return float(hits / denom)


def compute_spatial_event_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    percentile: float = 10.0,
    event_type: str = "drought",
) -> Dict[str, float]:
    """
    Convenience wrapper returning all segmentation/event metrics as a clean dictionary.
    """
    y_t_bin, y_p_bin, cutoff = binarize_soil_moisture(
        y_true, y_pred, percentile=percentile, event_type=event_type
    )

    dice = dice_coefficient(y_t_bin, y_p_bin)
    iou = intersection_over_union(y_t_bin, y_p_bin)
    csi = critical_success_index(y_t_bin, y_p_bin)

    return {
        f"{event_type}_cutoff_val": cutoff,
        f"{event_type}_dice": round(dice, 4),
        f"{event_type}_iou": round(iou, 4),
        f"{event_type}_csi": round(csi, 4),
    }
