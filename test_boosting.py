"""Test and compare gradient boosting models against baselines."""

import numpy as np
from sklearn.model_selection import train_test_split

from src.evaluation.regression_metrics import compute_regression_metrics
from src.models.boosting_regressors import train_lightgbm, train_xgboost
from src.models.ml_regressors import train_linear_baseline, train_random_forest


def main() -> None:
    """Run comparative benchmark across regression models."""
    print("---- Starting Boosting Models Benchmark ----\n")

    # Generate synthetic multimodal features (Sentinel-1, Sentinel-2, terrain)
    np.random.seed(42)
    n_samples = 250
    n_features = 9
    X = np.random.randn(n_samples, n_features)

    # Nonlinear target mimicking volumetric soil moisture [0.05, 0.45] m3/m3
    true_latent = (
        0.20
        + 0.08 * X[:, 0]
        - 0.05 * (X[:, 1] ** 2)
        + 0.06 * np.sin(X[:, 2])
        + 0.04 * X[:, 3] * X[:, 4]
        + np.random.normal(0, 0.02, size=n_samples)
    )
    y = np.clip(true_latent, 0.05, 0.45)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    models = {
        "Linear Regression": train_linear_baseline(X_train, y_train),
        "Random Forest": train_random_forest(X_train, y_train),
        "XGBoost": train_xgboost(X_train, y_train),
        "LightGBM": train_lightgbm(X_train, y_train),
    }

    print(
        f"{'Model':<20} | {'RMSE (m3/m3)':<14} | {'Pearson r':<10} | {'ubRMSE (m3/m3)':<14}"
    )
    print("-" * 65)

    for name, model in models.items():
        preds = model.predict(X_test)
        metrics = compute_regression_metrics(y_test, preds)
        print(
            f"{name:<20} | {metrics['rmse']:<14.4f} | {metrics['pearson_r']:<10.4f} | {metrics['ub_rmse']:<14.4f}"
        )

    print("\n---- Boosting Benchmark Completed Successfully! ----")


if __name__ == "__main__":
    main()
