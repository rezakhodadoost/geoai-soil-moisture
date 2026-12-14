"""
src/experiments/exp5_spatial_cqr_transfer.py
Experiment 5: Comparison of Standard CQR vs. Spatially-Weighted CQR 
in Bidirectional Transfer (Iowa <-> Manitoba).
"""

import os
import sys
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from src.evaluation.metrics import (
    compute_continuous_metrics,
    compute_uncertainty_metrics,
    discretize_soil_moisture,
    compute_classification_and_overlap_metrics,
)

def compute_spatial_weights(coords_calib, coords_eval, length_scale=10.0):
    """
    Computes spatial kernel weights for calibration samples based on 
    mean distance to target evaluation stations.
    """
    # Euclidean distance in feature/spatial proxy space
    dists = np.linalg.norm(coords_calib[:, None, :] - coords_eval[None, :, :], axis=2)
    mean_dists = dists.mean(axis=1)
    weights = np.exp(-mean_dists / (length_scale + 1e-6))
    weights /= np.sum(weights) + 1e-12
    return weights

def weighted_quantile(values, quantiles, sample_weight=None):
    """Computes weighted quantile for spatial conformal calibration."""
    values = np.array(values)
    quantiles = np.array(quantiles)
    if sample_weight is None:
        sample_weight = np.ones(len(values))
    sample_weight = np.array(sample_weight)
    
    sorter = np.argsort(values)
    values = values[sorter]
    sample_weight = sample_weight[sorter]
    
    weighted_quantiles = np.cumsum(sample_weight) - 0.5 * sample_weight
    weighted_quantiles /= np.sum(sample_weight)
    return np.interp(quantiles, weighted_quantiles, values)

def harmonize_dataset(df, domain_name):
    df = df.copy()
    if domain_name == "Iowa":
        df["target_sm"] = pd.to_numeric(df["sm5"], errors="coerce")
        df["feat_soil_temp_5"] = pd.to_numeric(df["st5"], errors="coerce")
        dt = pd.to_datetime(df["datetime"], errors="coerce")
    elif domain_name == "Manitoba":
        df["target_sm"] = pd.to_numeric(df["soil_moisture_mean"], errors="coerce")
        df["feat_soil_temp_5"] = pd.to_numeric(df["soil_temp_5"], errors="coerce")
        dt = pd.to_datetime(df["timestamp"], errors="coerce")
    
    df["feat_doy"] = dt.dt.day_of_year.astype(float)
    df["feat_hour"] = dt.dt.hour.astype(float)
    df["feat_doy_sin"] = np.sin(2 * np.pi * df["feat_doy"] / 365.25)
    df["feat_doy_cos"] = np.cos(2 * np.pi * df["feat_doy"] / 365.25)
    df["feat_hour_sin"] = np.sin(2 * np.pi * df["feat_hour"] / 24.0)
    df["feat_hour_cos"] = np.cos(2 * np.pi * df["feat_hour"] / 24.0)

    feature_cols = [
        "feat_soil_temp_5",
        "feat_doy_sin",
        "feat_doy_cos",
        "feat_hour_sin",
        "feat_hour_cos",
    ]

    valid_mask = df["target_sm"].notna()
    valid_mask &= (df["target_sm"] >= 0.0) & (df["target_sm"] <= 1.0)
    valid_mask &= (df["feat_soil_temp_5"] >= -50.0) & (df["feat_soil_temp_5"] <= 60.0)

    return df.loc[valid_mask].copy(), feature_cols

def run_spatial_cqr_experiment(source_df, target_df, features, direction_name, k_values=[50, 100, 250, 500]):
    print(f"\n>>> Running Comparative CQR: {direction_name}", flush=True)

    src_medians = source_df[features].median(numeric_only=True)
    X_src = source_df[features].fillna(src_medians).values.astype(float)
    y_src = source_df["target_sm"].values.astype(float)

    X_tgt = target_df[features].fillna(src_medians).values.astype(float)
    y_tgt = target_df["target_sm"].values.astype(float)

    # Base quantile regressors
    model_low = LGBMRegressor(objective="quantile", alpha=0.05, n_estimators=100, random_state=42, verbose=-1)
    model_med = LGBMRegressor(objective="regression", n_estimators=100, random_state=42, verbose=-1)
    model_high = LGBMRegressor(objective="quantile", alpha=0.95, n_estimators=100, random_state=42, verbose=-1)

    model_low.fit(X_src, y_src)
    model_med.fit(X_src, y_src)
    model_high.fit(X_src, y_src)

    results = []

    for k in k_values:
        np.random.seed(42)
        k_eff = min(k, len(y_tgt) - 100)
        perm = np.random.permutation(len(y_tgt))
        calib_idx = perm[:k_eff]
        eval_idx = perm[k_eff:]

        X_cal, y_cal = X_tgt[calib_idx], y_tgt[calib_idx]
        X_eval, y_eval = X_tgt[eval_idx], y_tgt[eval_idx]

        low_cal = model_low.predict(X_cal)
        high_cal = model_high.predict(X_cal)
        scores = np.maximum(low_cal - y_cal, y_cal - high_cal)

        # 1. Standard Uniform CQR
        q_level = np.ceil((k_eff + 1) * 0.90) / k_eff
        q_level = min(1.0, max(0.0, q_level))
        q_hat_std = float(np.quantile(scores, q_level, method="higher"))

        # 2. Spatial / Feature-Weighted CQR
        # Proxy spatial coords using localized temporal/thermal environment
        coords_cal = X_cal[:, :2]
        coords_ev = X_eval[:500, :2]  # Subsampled eval anchor
        weights = compute_spatial_weights(coords_cal, coords_ev)
        q_hat_spat = float(weighted_quantile(scores, q_level, sample_weight=weights))

        # Evaluate both methods
        for m_name, q_val in [("Standard_CQR", q_hat_std), ("Spatial_Weighted_CQR", q_hat_spat)]:
            pred_low = model_low.predict(X_eval) - q_val
            pred_high = model_high.predict(X_eval) + q_val
            unc = compute_uncertainty_metrics(y_eval, pred_low, pred_high)

            results.append({
                "direction": direction_name,
                "method": m_name,
                "k_samples": k,
                "q_hat": q_val,
                "picp_coverage": unc["picp_coverage"],
                "mpiw_width": unc["mpiw_width"],
            })
            print(f"[{direction_name}] [{m_name}] k={k:3d} | PICP={unc['picp_coverage']*100:.1f}% | Width={unc['mpiw_width']:.4f} | q_hat={q_val:.4f}", flush=True)

    return results

def main():
    print("[INIT] Starting WP5: Spatial vs Standard CQR Transfer Experiment...", flush=True)
    df_ia_raw = pd.read_csv("data/processed/iowa_ground_truth.csv")
    df_mb_raw = pd.read_csv("data/processed/manitoba_ground_truth.csv")

    df_ia, feats_ia = harmonize_dataset(df_ia_raw, "Iowa")
    df_mb, feats_mb = harmonize_dataset(df_mb_raw, "Manitoba")

    res_ia_mb = run_spatial_cqr_experiment(df_ia, df_mb, feats_ia, "Iowa_to_Manitoba")
    res_mb_ia = run_spatial_cqr_experiment(df_mb, df_ia, feats_ia, "Manitoba_to_Iowa")

    df_all = pd.DataFrame(res_ia_mb + res_mb_ia)
    out_csv = "reports/exp5_spatial_cqr_transfer_metrics.csv"
    df_all.to_csv(out_csv, index=False)
    print(f"\n[SUCCESS] WP5 Experiment completed. Saved to: {out_csv}", flush=True)

if __name__ == "__main__":
    main()
