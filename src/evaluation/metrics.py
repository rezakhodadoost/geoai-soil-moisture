"""
src/evaluation/metrics.py
Comprehensive Evaluation Suite for Soil Moisture Estimation and Spatial Adaptation.
"""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    cohen_kappa_score,
    confusion_matrix,
    r2_score,
    mean_squared_error,
    mean_absolute_error,
)


def compute_continuous_metrics(y_true, y_pred):
    """Computes standard and hydrological regression metrics (RMSE, ubRMSE, MAE, R2, KGE)."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    valid_mask = ~np.isnan(y_true) & ~np.isnan(y_pred)
    y_t, y_p = y_true[valid_mask], y_pred[valid_mask]

    if len(y_t) == 0:
        return {"rmse": np.nan, "ubrmse": np.nan, "mae": np.nan, "r2": np.nan, "kge": np.nan}

    mse = mean_squared_error(y_t, y_p)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_t, y_p)
    r2 = r2_score(y_t, y_p)

    # Unbiased RMSE (ubRMSE)
    mean_bias = np.mean(y_p) - np.mean(y_t)
    ubrmse = np.sqrt(np.maximum(0.0, mse - mean_bias**2))

    # Kling-Gupta Efficiency (KGE)
    std_t = np.std(y_t)
    std_p = np.std(y_p)
    mean_t = np.mean(y_t)
    mean_p = np.mean(y_p)

    if std_t > 1e-7 and std_p > 1e-7 and mean_t > 1e-7:
        r = np.corrcoef(y_t, y_p)[0, 1]
        alpha = std_p / std_t
        beta = mean_p / mean_t
        kge = 1.0 - np.sqrt((r - 1.0)**2 + (alpha - 1.0)**2 + (beta - 1.0)**2)
    else:
        kge = np.nan

    return {"rmse": rmse, "ubrmse": ubrmse, "mae": mae, "r2": r2, "kge": kge}


def compute_uncertainty_metrics(y_true, lower_bound, upper_bound):
    """Computes PICP (Empirical Coverage) and MPIW (Interval Width)."""
    y_true = np.asarray(y_true, dtype=float)
    lower = np.asarray(lower_bound, dtype=float)
    upper = np.asarray(upper_bound, dtype=float)

    valid = ~np.isnan(y_true) & ~np.isnan(lower) & ~np.isnan(upper)
    y_t, l_b, u_b = y_true[valid], lower[valid], upper[valid]

    if len(y_t) == 0:
        return {"picp_coverage": np.nan, "mpiw_width": np.nan}

    covered = (y_t >= l_b) & (y_t <= u_b)
    picp = float(np.mean(covered))
    mpiw = float(np.mean(u_b - l_b))

    return {"picp_coverage": picp, "mpiw_width": mpiw}


def discretize_soil_moisture(values, thresholds=None):
    """Discretizes continuous soil moisture into 3 regimes (Deficit, Normal, Saturated)."""
    values = np.asarray(values, dtype=float)
    if thresholds is None:
        q25 = float(np.nanpercentile(values, 25))
        q75 = float(np.nanpercentile(values, 75))
        thresholds = (q25, q75)
    else:
        q25, q75 = thresholds

    classes = np.zeros_like(values, dtype=int)
    classes[values < q25] = 0
    classes[(values >= q25) & (values <= q75)] = 1
    classes[values > q75] = 2
    return classes, thresholds


def compute_classification_and_overlap_metrics(y_true_cls, y_pred_cls, num_classes=3):
    """
    Computes exact segmentation/classification metrics:
    Overall Accuracy, Macro/Weighted F1, Mean IoU, Dice, Cohen's Kappa, and Per-class scores.
    """
    oa = accuracy_score(y_true_cls, y_pred_cls)
    macro_f1 = f1_score(y_true_cls, y_pred_cls, average="macro", zero_division=0)
    weighted_f1 = f1_score(y_true_cls, y_pred_cls, average="weighted", zero_division=0)
    per_class_f1 = f1_score(y_true_cls, y_pred_cls, average=None, zero_division=0)
    kappa = cohen_kappa_score(y_true_cls, y_pred_cls)

    cm = confusion_matrix(y_true_cls, y_pred_cls, labels=list(range(num_classes)))
    ious = []
    dices = []
    for c in range(num_classes):
        tp = cm[c, c]
        fp = cm[:, c].sum() - tp
        fn = cm[c, :].sum() - tp
        denom_iou = tp + fp + fn
        denom_dice = 2 * tp + fp + fn

        iou_c = tp / denom_iou if denom_iou > 0 else 0.0
        dice_c = (2 * tp) / denom_dice if denom_dice > 0 else 0.0
        ious.append(iou_c)
        dices.append(dice_c)

    mean_iou = float(np.mean(ious))
    mean_dice = float(np.mean(dices))

    results = {
        "overall_accuracy": oa,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "mean_iou": mean_iou,
        "dice": mean_dice,
        "cohen_kappa": kappa,
    }
    for c in range(num_classes):
        results[f"f1_class_{c}"] = per_class_f1[c] if c < len(per_class_f1) else 0.0
        results[f"iou_class_{c}"] = ious[c]
        results[f"dice_class_{c}"] = dices[c]

    return results


def compute_transfer_gain_metrics(source_baseline_metric, zero_shot_metric, few_shot_metric, k_samples):
    """Computes Relative Performance Drop (RPD), Adaptation Gain, and Sample Efficiency."""
    rpd = (source_baseline_metric - zero_shot_metric) / (source_baseline_metric + 1e-8)
    adaptation_gain = few_shot_metric - zero_shot_metric
    sample_efficiency = adaptation_gain / k_samples if k_samples > 0 else 0.0

    return {
        "relative_performance_drop": rpd,
        "adaptation_gain": adaptation_gain,
        "sample_efficiency": sample_efficiency,
    }
