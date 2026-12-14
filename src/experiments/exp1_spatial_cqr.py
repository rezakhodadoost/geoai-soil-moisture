"""Experiment 1: Spatial Conformal Quantile Regression (CQR) on PALS Airborne Observations.

Assesses empirical coverage and prediction interval width under spatial block holdouts.
"""

from pathlib import Path
import os
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score

# Set single thread for BLAS/OMP stability
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"


def run_spatial_cqr(
    data_path: str | Path, alpha: float = 0.1, n_blocks: int = 5
):
    """Run spatial block cross-validation with Conformalized Quantile Regression."""
    path = Path(data_path)
    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")

    df = pd.read_csv(path)

    features = [
        "tb_v",
        "tb_h",
        "npdi",
        "t_soil",
        "t_veg",
        "vwc",
        "sand_pct",
        "clay_pct",
    ]
    target = "vsm"

    df_clean = df.dropna(subset=features + [target, "latitude", "longitude"]).copy()

    # Create spatial block folds using latitude quantiles
    df_clean["spatial_block"] = pd.qcut(
        df_clean["latitude"], q=n_blocks, labels=False
    )

    q_low = alpha / 2.0
    q_high = 1.0 - alpha / 2.0

    coverages = []
    interval_widths = []
    rmses = []
    r2_scores = []

    print(
        f"--- Starting Spatial CQR (Target Coverage: {(1 - alpha)*100:.0f}%, Blocks: {n_blocks}) ---"
    )

    for fold in range(n_blocks):
        train_df = df_clean[df_clean["spatial_block"] != fold]
        test_df = df_clean[df_clean["spatial_block"] == fold]

        # Further split train into proper train and calibration set for Conformalization
        calib_mask = np.random.RandomState(42).rand(len(train_df)) < 0.2
        calib_df = train_df[calib_mask]
        fit_df = train_df[~calib_mask]

        X_fit, y_fit = fit_df[features].values, fit_df[target].values
        X_cal, y_cal = calib_df[features].values, calib_df[target].values
        X_test, y_test = test_df[features].values, test_df[target].values

        # 1. Fit Point Estimator (Median)
        med_model = GradientBoostingRegressor(
            loss="squared_error", random_state=42, n_estimators=100
        )
        med_model.fit(X_fit, y_fit)
        y_pred = med_model.predict(X_test)

        # 2. Fit Lower and Upper Quantile Regressors
        low_model = GradientBoostingRegressor(
            loss="quantile", alpha=q_low, random_state=42, n_estimators=100
        )
        low_model.fit(X_fit, y_fit)

        high_model = GradientBoostingRegressor(
            loss="quantile", alpha=q_high, random_state=42, n_estimators=100
        )
        high_model.fit(X_fit, y_fit)

        # 3. Conformal Calibration step
        cal_low = low_model.predict(X_cal)
        cal_high = high_model.predict(X_cal)

        # Non-conformity scores
        e_low = cal_low - y_cal
        e_high = y_cal - cal_high
        scores = np.maximum(e_low, e_high)

        # Compute conformal adjustment factor (finite sample correction)
        n_cal = len(scores)
        q_level = np.ceil((n_cal + 1) * (1 - alpha)) / n_cal
        q_level = min(max(q_level, 0.0), 1.0)
        q_hat = np.quantile(scores, q_level)

        # 4. Predict on Test Block
        test_low = low_model.predict(X_test) - q_hat
        test_high = high_model.predict(X_test) + q_hat

        # Ensure physical bounds [0, 1]
        test_low = np.clip(test_low, 0.0, 1.0)
        test_high = np.clip(test_high, 0.0, 1.0)

        # Metrics
        covered = (y_test >= test_low) & (y_test <= test_high)
        cov = np.mean(covered)
        width = np.mean(test_high - test_low)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)

        coverages.append(cov)
        interval_widths.append(width)
        rmses.append(rmse)
        r2_scores.append(r2)

        print(
            f"Fold {fold+1}/{n_blocks} -> Coverage: {cov*100:.2f}% | Width: {width:.4f} m³/m³ | RMSE: {rmse:.4f} | R²: {r2:.4f}"
        )

    print("\n================ FINAL RESULTS ================")
    print(f"Mean Spatial Coverage: {np.mean(coverages)*100:.2f}% (Target: 90%)")
    print(
        f"Mean Prediction Interval Width: {np.mean(interval_widths):.4f} m³/m³"
    )
    print(f"Mean RMSE: {np.mean(rmses):.4f} m³/m³")
    print(f"Mean R²: {np.mean(r2_scores):.4f}")


if __name__ == "__main__":
    pals_file = Path("data/processed/iowa_pals_cleaned.csv")
    if not pals_file.exists():
        pals_file = Path(
            "SV16I_PLTBSM_PALS_VSM_SFhi_M500_v033_v064_20160814_both_cleaned.csv"
        )
    run_spatial_cqr(pals_file)
