"""
Experiment 4: Cross-Regional Transferability and Conformal Adaptation.
Source Domain: Iowa Ground Truth (55,045 samples, Agricultural Corn/Soybean Belt)
Target Domain: Manitoba Ground Truth (9,899 samples, Prairie Agricultural Region)

Evaluates:
1. Zero-shot domain transfer performance
2. Few-shot target domain conformal calibration (Adaptation)
"""

import os
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"


def run_cross_domain_transfer(
    iowa_path: str | Path,
    manitoba_path: str | Path,
    alpha: float = 0.1,
    few_shot_sizes: list[int] = [50, 100, 250, 500],
):
    print("=== Experiment 4: Cross-Regional Transfer (Iowa -> Manitoba) ===")

    # 1. Load Datasets
    df_ia = pd.read_csv(iowa_path)
    df_mb = pd.read_csv(manitoba_path)

    # 2. Harmonize timestamps & temporal features
    df_ia["datetime"] = pd.to_datetime(df_ia["datetime"])
    df_ia["doy"] = df_ia["datetime"].dt.dayofyear
    df_ia["hour"] = df_ia["datetime"].dt.hour
    df_ia["soil_temp"] = df_ia["st5"]
    df_ia["soil_moisture"] = df_ia["sm5"]

    df_mb["timestamp"] = pd.to_datetime(df_mb["timestamp"])
    df_mb["doy"] = df_mb["timestamp"].dt.dayofyear
    df_mb["hour"] = df_mb["timestamp"].dt.hour
    # Use average soil temp in Manitoba
    temp_cols = [c for c in ["sun_soil_temp", "shade_soil_temp"] if c in df_mb.columns]
    df_mb["soil_temp"] = df_mb[temp_cols].mean(axis=1)
    df_mb["soil_moisture"] = df_mb["soil_moisture_mean"]

    shared_features = ["soil_temp", "doy", "hour"]
    target = "soil_moisture"

    # Filter valid rows
    clean_ia = df_ia.dropna(subset=shared_features + [target]).copy()
    clean_mb = df_mb.dropna(subset=shared_features + [target]).copy()

    print(f"Source (Iowa) Clean Samples: {len(clean_ia):,}")
    print(f"Target (Manitoba) Clean Samples: {len(clean_mb):,}")

    X_src = clean_ia[shared_features].values
    y_src = clean_ia[target].values

    q_low = alpha / 2.0
    q_high = 1.0 - alpha / 2.0

    # 3. Train Source Models on Iowa
    print("\nTraining Source Models on Iowa Domain...")
    med_model = GradientBoostingRegressor(loss="squared_error", n_estimators=100, random_state=42)
    low_model = GradientBoostingRegressor(loss="quantile", alpha=q_low, n_estimators=100, random_state=42)
    high_model = GradientBoostingRegressor(loss="quantile", alpha=q_high, n_estimators=100, random_state=42)

    med_model.fit(X_src, y_src)
    low_model.fit(X_src, y_src)
    high_model.fit(X_src, y_src)

    # 4. Zero-Shot Evaluation on Target (Manitoba)
    X_tgt = clean_mb[shared_features].values
    y_tgt = clean_mb[target].values

    y_pred_zero = med_model.predict(X_tgt)
    zero_rmse = np.sqrt(mean_squared_error(y_tgt, y_pred_zero))
    zero_mae = mean_absolute_error(y_tgt, y_pred_zero)
    zero_r2 = r2_score(y_tgt, y_pred_zero)

    # Raw quantile coverage before conformal adjustment
    pred_low_raw = np.clip(low_model.predict(X_tgt), 0.0, 1.0)
    pred_high_raw = np.clip(high_model.predict(X_tgt), 0.0, 1.0)
    zero_cov = np.mean((y_tgt >= pred_low_raw) & (y_tgt <= pred_high_raw))
    zero_width = np.mean(pred_high_raw - pred_low_raw)

    print("\n--- ZERO-SHOT TRANSFER (Iowa -> Manitoba) ---")
    print(f"RMSE: {zero_rmse:.4f} m³/m³ | MAE: {zero_mae:.4f} | R²: {zero_r2:.4f}")
    print(f"Raw Empirical Coverage (90% Target): {zero_cov*100:.2f}% | Interval Width: {zero_width:.4f} m³/m³")

    # 5. Few-Shot Conformal Target Adaptation
    print("\n--- FEW-SHOT TARGET CONFORMAL ADAPTATION ---")
    np.random.seed(42)
    indices = np.random.permutation(len(clean_mb))

    adaptation_results = []

    for k in few_shot_sizes:
        cal_idx = indices[:k]
        test_idx = indices[k:]

        X_tgt_cal = X_tgt[cal_idx]
        y_tgt_cal = y_tgt[cal_idx]

        X_tgt_test = X_tgt[test_idx]
        y_tgt_test = y_tgt[test_idx]

        # Calculate non-conformity scores on Target few-shot samples
        cal_low = low_model.predict(X_tgt_cal)
        cal_high = high_model.predict(X_tgt_cal)
        scores = np.maximum(cal_low - y_tgt_cal, y_tgt_cal - cal_high)

        # Finite-sample conformal correction
        n_cal = len(scores)
        q_level = min(max(np.ceil((n_cal + 1) * (1 - alpha)) / n_cal, 0.0), 1.0)
        q_hat = np.quantile(scores, q_level)

        # Target test predictions with conformal adaptation
        test_low = np.clip(low_model.predict(X_tgt_test) - q_hat, 0.0, 1.0)
        test_high = np.clip(high_model.predict(X_tgt_test) + q_hat, 0.0, 1.0)

        adapted_cov = np.mean((y_tgt_test >= test_low) & (y_tgt_test <= test_high))
        adapted_width = np.mean(test_high - test_low)

        print(
            f"Few-Shot Size (k={k:3d}) -> Adapted Coverage: {adapted_cov*100:.2f}% (Target: 90%) | Width: {adapted_width:.4f} m³/m³ (q_hat: {q_hat:+.4f})"
        )

        adaptation_results.append({
            "k_samples": k,
            "coverage": adapted_cov,
            "width": adapted_width,
            "q_hat": q_hat,
        })

    # Save results
    reports_dir = Path("reports")
    reports_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(adaptation_results).to_csv(reports_dir / "exp4_transfer_results.csv", index=False)
    print(f"\nSaved transfer results to {reports_dir / 'exp4_transfer_results.csv'}")


if __name__ == "__main__":
    ia_csv = Path("data/processed/iowa_ground_truth.csv")
    mb_csv = Path("data/processed/manitoba_ground_truth.csv")
    run_cross_domain_transfer(ia_csv, mb_csv)
