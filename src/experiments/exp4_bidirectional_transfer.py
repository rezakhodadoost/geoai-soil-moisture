"""
src/experiments/exp4_bidirectional_transfer.py
Bidirectional transfer between SMAPVEX16-IA and SMAPVEX16-MB with unbuffered diagnostic logs.
"""

import os
import sys
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

# Add project root directory to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

try:
    from src.evaluation.metrics import (
        compute_continuous_metrics,
        compute_uncertainty_metrics,
        discretize_soil_moisture,
        compute_classification_and_overlap_metrics,
        compute_transfer_gain_metrics,
    )
    print("[INIT] Metrics module successfully loaded.", flush=True)
except Exception as e:
    print(f"[ERROR] Failed to import metrics: {e}", flush=True)
    sys.exit(1)


def harmonize_dataset(df, domain_name):
    print(f"[HARMONIZE] Processing {domain_name} dataset with {len(df):,} raw rows...", flush=True)
    df = df.copy()

    if domain_name == "Iowa":
        df["target_sm"] = pd.to_numeric(df["sm5"], errors="coerce")
        df["feat_soil_temp_5"] = pd.to_numeric(df["st5"], errors="coerce")
        dt = pd.to_datetime(df["datetime"], errors="coerce")
    elif domain_name == "Manitoba":
        df["target_sm"] = pd.to_numeric(df["soil_moisture_mean"], errors="coerce")
        df["feat_soil_temp_5"] = pd.to_numeric(df["soil_temp_5"], errors="coerce")
        dt = pd.to_datetime(df["timestamp"], errors="coerce")
    else:
        raise ValueError(f"Unknown domain: {domain_name}")

    # Temporal feature engineering
    df["feat_doy"] = dt.dt.dayofyear.astype(float)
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

    # Valid physical bounds
    valid_mask = df["target_sm"].notna()
    valid_mask &= (df["target_sm"] >= 0.0) & (df["target_sm"] <= 1.0)
    valid_mask &= (df["feat_soil_temp_5"] >= -50.0) & (df["feat_soil_temp_5"] <= 60.0)

    df_clean = df.loc[valid_mask].copy()
    print(f"[HARMONIZE] {domain_name} retained {len(df_clean):,} valid rows after filtering.", flush=True)

    if len(df_clean) == 0:
        raise ValueError(f"[ERROR] Zero rows remained for {domain_name}! Check unit bounds or missing values.")

    return df_clean, feature_cols


def run_transfer_direction(source_df, target_df, features, direction_name, k_values=[0, 50, 100, 250, 500]):
    print(f"\n=======================================================", flush=True)
    print(f"Running Transfer Direction: {direction_name}", flush=True)
    print(f"Source samples: {len(source_df):,} | Target samples: {len(target_df):,}", flush=True)
    print(f"Features: {features}", flush=True)
    print(f"=======================================================", flush=True)

    src_medians = source_df[features].median(numeric_only=True)
    X_src = source_df[features].fillna(src_medians).values.astype(float)
    y_src = source_df["target_sm"].values.astype(float)

    X_tgt = target_df[features].fillna(src_medians).values.astype(float)
    y_tgt = target_df["target_sm"].values.astype(float)

    print("Fitting Source Domain Regressors (LightGBM Quantiles)...", flush=True)
    model_low = LGBMRegressor(objective="quantile", alpha=0.05, n_estimators=100, random_state=42, verbose=-1)
    model_med = LGBMRegressor(objective="regression", n_estimators=100, random_state=42, verbose=-1)
    model_high = LGBMRegressor(objective="quantile", alpha=0.95, n_estimators=100, random_state=42, verbose=-1)

    model_low.fit(X_src, y_src)
    model_med.fit(X_src, y_src)
    model_high.fit(X_src, y_src)
    print("Regressors successfully trained.", flush=True)

    y_tgt_cls, tgt_thresholds = discretize_soil_moisture(y_tgt)

    src_pred = model_med.predict(X_src)
    src_cls, src_thresholds = discretize_soil_moisture(y_src)
    pred_src_cls, _ = discretize_soil_moisture(src_pred, thresholds=src_thresholds)
    src_overlap = compute_classification_and_overlap_metrics(src_cls, pred_src_cls)
    src_in_domain_f1 = src_overlap["macro_f1"]

    results = []
    zero_shot_f1 = None

    for k in k_values:
        np.random.seed(42)
        if k == 0:
            eval_idx = np.arange(len(y_tgt))
            q_hat = 0.0
        else:
            k_eff = min(k, len(y_tgt) - 100)
            perm = np.random.permutation(len(y_tgt))
            calib_idx = perm[:k_eff]
            eval_idx = perm[k_eff:]

            X_cal, y_cal = X_tgt[calib_idx], y_tgt[calib_idx]
            low_cal = model_low.predict(X_cal)
            high_cal = model_high.predict(X_cal)
            scores = np.maximum(low_cal - y_cal, y_cal - high_cal)

            q_level = np.ceil((k_eff + 1) * 0.90) / k_eff
            q_level = min(1.0, max(0.0, q_level))
            q_hat = float(np.quantile(scores, q_level, method="higher"))

        X_eval = X_tgt[eval_idx]
        y_eval = y_tgt[eval_idx]
        y_eval_cls = y_tgt_cls[eval_idx]

        pred_med = model_med.predict(X_eval)
        pred_low = model_low.predict(X_eval) - q_hat
        pred_high = model_high.predict(X_eval) + q_hat

        cont = compute_continuous_metrics(y_eval, pred_med)
        unc = compute_uncertainty_metrics(y_eval, pred_low, pred_high)
        pred_cls, _ = discretize_soil_moisture(pred_med, thresholds=tgt_thresholds)
        overlap = compute_classification_and_overlap_metrics(y_eval_cls, pred_cls)

        if k == 0:
            zero_shot_f1 = overlap["macro_f1"]

        trans = compute_transfer_gain_metrics(
            source_baseline_metric=src_in_domain_f1,
            zero_shot_metric=zero_shot_f1,
            few_shot_metric=overlap["macro_f1"],
            k_samples=k
        )

        row = {
            "direction": direction_name,
            "k_samples": k,
            **cont,
            **unc,
            **overlap,
            **trans
        }
        results.append(row)
        print(f"k={k:3d} | RMSE={cont['rmse']:.4f} | ubRMSE={cont['ubrmse']:.4f} | R2={cont['r2']:.3f} | Macro-F1={overlap['macro_f1']:.3f} | Dice={overlap['dice']:.3f} | mIoU={overlap['mean_iou']:.3f} | PICP={unc['picp_coverage']*100:.1f}% | Width={unc['mpiw_width']:.4f}", flush=True)

    return results


def main():
    print("[MAIN] Starting bidirectional transfer experiment...", flush=True)
    os.makedirs("reports", exist_ok=True)

    ia_path = "data/processed/iowa_ground_truth.csv"
    mb_path = "data/processed/manitoba_ground_truth.csv"

    if not os.path.exists(ia_path) or not os.path.exists(mb_path):
        print(f"[ERROR] Data files missing! ia_path exists: {os.path.exists(ia_path)}, mb_path exists: {os.path.exists(mb_path)}", flush=True)
        return

    print("Reading CSV files...", flush=True)
    df_ia_raw = pd.read_csv(ia_path)
    df_mb_raw = pd.read_csv(mb_path)

    df_ia, features_ia = harmonize_dataset(df_ia_raw, "Iowa")
    df_mb, features_mb = harmonize_dataset(df_mb_raw, "Manitoba")

    # Direction 1: Iowa -> Manitoba
    res_ia_to_mb = run_transfer_direction(df_ia, df_mb, features_ia, "Iowa_to_Manitoba")

    # Direction 2: Manitoba -> Iowa
    res_mb_to_ia = run_transfer_direction(df_mb, df_ia, features_ia, "Manitoba_to_Iowa")

    df_all = pd.DataFrame(res_ia_to_mb + res_mb_to_ia)
    out_csv = "reports/exp4_bidirectional_transfer_metrics.csv"
    df_all.to_csv(out_csv, index=False)
    print(f"\n[SUCCESS] Bidirectional transfer metrics successfully saved to: {out_csv}", flush=True)


if __name__ == "__main__":
    main()
