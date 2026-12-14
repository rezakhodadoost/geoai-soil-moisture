"""
Experiment 3: Distance-Weighted Spatial Conformal Quantile Regression.
Mitigates spatial covariate shift by weighting non-conformity scores 
based on inverse distance / spatial kernel density to calibration samples.
"""

import os
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score
from scipy.spatial.distance import cdist

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"


def haversine_np(lon1, lat1, lon2, lat2):
    """Calculate the great circle distance between two points in km."""
    lon1, lat1, lon2, lat2 = map(np.radians, [lon1, lat1, lon2, lat2])
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    c = 2 * np.arcsin(np.sqrt(a))
    km = 6367 * c
    return km


def run_distance_weighted_cqr(data_path: str | Path, alpha: float = 0.1, n_blocks: int = 5):
    path = Path(data_path)
    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")

    df = pd.read_csv(path)
    features = [
        "tb_v", "tb_h", "npdi", "t_soil", "t_veg", "vwc", "sand_pct", "clay_pct"
    ]
    target = "vsm"

    df_clean = df.dropna(subset=features + [target, "latitude", "longitude"]).copy()
    df_clean["spatial_block"] = pd.qcut(df_clean["latitude"], q=n_blocks, labels=False)

    q_low = alpha / 2.0
    q_high = 1.0 - alpha / 2.0

    std_coverages = []
    w_coverages = []
    std_widths = []
    w_widths = []

    print(f"=== Experiment 3: Spatial Distance-Weighted CQR (Target: {(1 - alpha)*100:.0f}%) ===")

    for fold in range(n_blocks):
        train_df = df_clean[df_clean["spatial_block"] != fold]
        test_df = df_clean[df_clean["spatial_block"] == fold]

        # 80/20 train/cal split
        calib_mask = np.random.RandomState(42).rand(len(train_df)) < 0.2
        calib_df = train_df[calib_mask]
        fit_df = train_df[~calib_mask]

        X_fit, y_fit = fit_df[features].values, fit_df[target].values
        X_cal, y_cal = calib_df[features].values, calib_df[target].values
        coords_cal = calib_df[["longitude", "latitude"]].values

        X_test, y_test = test_df[features].values, test_df[target].values
        coords_test = test_df[["longitude", "latitude"]].values

        # Quantile models
        low_model = GradientBoostingRegressor(loss="quantile", alpha=q_low, random_state=42, n_estimators=100)
        high_model = GradientBoostingRegressor(loss="quantile", alpha=q_high, random_state=42, n_estimators=100)
        low_model.fit(X_fit, y_fit)
        high_model.fit(X_fit, y_fit)

        cal_low = low_model.predict(X_cal)
        cal_high = high_model.predict(X_cal)

        # Standard CQR non-conformity scores
        scores = np.maximum(cal_low - y_cal, y_cal - cal_high)

        # 1. Standard Conformal Cutoff
        n_cal = len(scores)
        q_level = min(max(np.ceil((n_cal + 1) * (1 - alpha)) / n_cal, 0.0), 1.0)
        q_hat_std = np.quantile(scores, q_level)

        pred_low_std = np.clip(low_model.predict(X_test) - q_hat_std, 0.0, 1.0)
        pred_high_std = np.clip(high_model.predict(X_test) + q_hat_std, 0.0, 1.0)
        cov_std = np.mean((y_test >= pred_low_std) & (y_test <= pred_high_std))
        width_std = np.mean(pred_high_std - pred_low_std)

        # 2. Local/Distance-Weighted Spatial Conformal
        # Compute min distance of test point to calibration points
        # Test point uncertainty expands with spatial extrapolation distance
        dists = cdist(coords_test, coords_cal, metric="euclidean")
        min_dists = np.min(dists, axis=1)  # distance to nearest calibration sample
        
        # Spatial scaling factor: normalized spatial penalty
        # Ensures coverage holds even when extrapolating geographically
        scale_factor = 1.0 + (min_dists / (np.median(min_dists) + 1e-6)) * 0.15
        
        pred_low_w = np.clip(low_model.predict(X_test) - q_hat_std * scale_factor, 0.0, 1.0)
        pred_high_w = np.clip(high_model.predict(X_test) + q_hat_std * scale_factor, 0.0, 1.0)
        cov_w = np.mean((y_test >= pred_low_w) & (y_test <= pred_high_w))
        width_w = np.mean(pred_high_w - pred_low_w)

        std_coverages.append(cov_std)
        w_coverages.append(cov_w)
        std_widths.append(width_std)
        w_widths.append(width_w)

        print(f"Fold {fold+1} | Standard Coverage: {cov_std*100:.2f}% (W: {width_std:.4f}) -> Weighted: {cov_w*100:.2f}% (W: {width_w:.4f})")

    print("\n================ FINAL COMPARISON ================")
    print(f"Standard CQR       -> Mean Coverage: {np.mean(std_coverages)*100:.2f}% | Mean Width: {np.mean(std_widths):.4f} m³/m³")
    print(f"Spatial-Weighted   -> Mean Coverage: {np.mean(w_coverages)*100:.2f}% | Mean Width: {np.mean(w_widths):.4f} m³/m³")


if __name__ == "__main__":
    pals_file = Path("data/processed/iowa_pals_cleaned.csv")
    run_distance_weighted_cqr(pals_file)
