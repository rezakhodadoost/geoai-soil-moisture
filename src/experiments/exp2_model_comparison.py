"""
Experiment 2: Comprehensive Model Comparison with Uncertainty Quantification.
Evaluates Random Forest, XGBoost, LightGBM, and CQR under Spatial Block K-Fold.
Saves quantitative benchmarking metrics to reports/exp2_metrics.csv.
"""

from pathlib import Path
import os
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import xgboost as xgb
import lightgbm as lgb

# Ensure single-thread stability across scientific BLAS libraries
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"


def evaluate_models(data_path: str | Path, alpha: float = 0.1, n_blocks: int = 5):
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

    models = {
        "Random_Forest": RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=1),
        "XGBoost": xgb.XGBRegressor(n_estimators=100, learning_rate=0.08, random_state=42, n_jobs=1),
        "LightGBM": lgb.LGBMRegressor(n_estimators=100, learning_rate=0.08, random_state=42, n_jobs=1, verbose=-1),
    }

    fold_results = []

    print(f"=== Starting Experiment 2: Model Comparison (Blocks: {n_blocks}, Alpha: {alpha}) ===")

    for fold in range(n_blocks):
        print(f"\n--- Processing Spatial Block Fold {fold + 1}/{n_blocks} ---")
        train_df = df_clean[df_clean["spatial_block"] != fold]
        test_df = df_clean[df_clean["spatial_block"] == fold]

        # Calibration split for uncertainty methods (20% of train)
        calib_mask = np.random.RandomState(42).rand(len(train_df)) < 0.2
        calib_df = train_df[calib_mask]
        fit_df = train_df[~calib_mask]

        X_fit, y_fit = fit_df[features].values, fit_df[target].values
        X_cal, y_cal = calib_df[features].values, calib_df[target].values
        X_test, y_test = test_df[features].values, test_df[target].values
        X_train_full, y_train_full = train_df[features].values, train_df[target].values

        # 1. Standard Regression Models Evaluation
        for name, model in models.items():
            model.fit(X_train_full, y_train_full)
            preds = model.predict(X_test)

            rmse = np.sqrt(mean_squared_error(y_test, preds))
            mae = mean_absolute_error(y_test, preds)
            r2 = r2_score(y_test, preds)

            fold_results.append({
                "fold": fold + 1,
                "model": name,
                "rmse": rmse,
                "mae": mae,
                "r2": r2,
                "coverage_90": np.nan,
                "interval_width": np.nan,
            })
            print(f"[{name}] RMSE: {rmse:.4f} | MAE: {mae:.4f} | R²: {r2:.4f}")

        # 2. Conformal Quantile Regression (CQR) Baseline
        low_model = GradientBoostingRegressor(loss="quantile", alpha=q_low, random_state=42, n_estimators=100)
        high_model = GradientBoostingRegressor(loss="quantile", alpha=q_high, random_state=42, n_estimators=100)
        med_model = GradientBoostingRegressor(loss="squared_error", random_state=42, n_estimators=100)

        low_model.fit(X_fit, y_fit)
        high_model.fit(X_fit, y_fit)
        med_model.fit(X_fit, y_fit)

        cal_low = low_model.predict(X_cal)
        cal_high = high_model.predict(X_cal)

        scores = np.maximum(cal_low - y_cal, y_cal - cal_high)
        n_cal = len(scores)
        q_level = min(max(np.ceil((n_cal + 1) * (1 - alpha)) / n_cal, 0.0), 1.0)
        q_hat = np.quantile(scores, q_level)

        pred_med = med_model.predict(X_test)
        pred_low = np.clip(low_model.predict(X_test) - q_hat, 0.0, 1.0)
        pred_high = np.clip(high_model.predict(X_test) + q_hat, 0.0, 1.0)

        cqr_rmse = np.sqrt(mean_squared_error(y_test, pred_med))
        cqr_mae = mean_absolute_error(y_test, pred_med)
        cqr_r2 = r2_score(y_test, pred_med)
        cqr_cov = np.mean((y_test >= pred_low) & (y_test <= pred_high))
        cqr_width = np.mean(pred_high - pred_low)

        fold_results.append({
            "fold": fold + 1,
            "model": "CQR_GradientBoosting",
            "rmse": cqr_rmse,
            "mae": cqr_mae,
            "r2": cqr_r2,
            "coverage_90": cqr_cov,
            "interval_width": cqr_width,
        })
        print(f"[CQR_GB] RMSE: {cqr_rmse:.4f} | R²: {cqr_r2:.4f} | Coverage: {cqr_cov*100:.2f}% | Width: {cqr_width:.4f}")

    results_df = pd.DataFrame(fold_results)

    # Summary table
    summary = results_df.groupby("model").agg({
        "rmse": ["mean", "std"],
        "mae": ["mean", "std"],
        "r2": ["mean", "std"],
        "coverage_90": ["mean"],
        "interval_width": ["mean"],
    }).reset_index()

    reports_dir = Path("reports")
    reports_dir.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(reports_dir / "exp2_fold_results.csv", index=False)
    summary.to_csv(reports_dir / "exp2_summary_metrics.csv", index=False)

    print("\n================ BENCHMARK SUMMARY (MEAN ACROSS FOLDS) ================")
    summary_print = results_df.groupby("model").mean(numeric_only=True)
    print(summary_print[["rmse", "mae", "r2", "coverage_90", "interval_width"]].round(4).to_string())
    print(f"\nFull detailed results saved to {reports_dir / 'exp2_summary_metrics.csv'}")


if __name__ == "__main__":
    pals_file = Path("data/processed/iowa_pals_cleaned.csv")
    evaluate_models(pals_file)
