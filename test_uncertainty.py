"""
Test script for Uncertainty Quantification pipeline.
Verifies quantile model training, interval prediction, and evaluation metrics (PICP, MPIW).
"""

import numpy as np
from src.models.uncertainty import train_quantile_regressors, predict_intervals
from src.evaluation.uncertainty_metrics import compute_uncertainty_metrics


def main():
    print("---- Starting Uncertainty Pipeline Test ----\n")

    # Generate synthetic feature matrix and target values
    np.random.seed(42)
    n_samples = 400
    n_features = 6

    X = np.random.randn(n_samples, n_features)
    # Target with heteroscedastic noise (noise increases with X[:, 0])
    noise = np.random.normal(0, 0.02 + 0.01 * np.abs(X[:, 0]), size=n_samples)
    y = 0.25 + 0.05 * X[:, 0] - 0.03 * X[:, 1] + noise

    # Split into train and test sets
    train_idx = int(0.75 * n_samples)
    X_train, X_test = X[:train_idx], X[train_idx:]
    y_train, y_test = y[:train_idx], y[train_idx:]

    # Train quantile regression models
    print("Training Quantile Regressors (q=0.05, q=0.50, q=0.95)...")
    models = train_quantile_regressors(X_train, y_train, n_estimators=60)

    # Predict prediction intervals
    y_lower, y_median, y_upper = predict_intervals(models, X_test)

    # Compute PICP and MPIW via project evaluation metrics
    unc_metrics = compute_uncertainty_metrics(y_test, y_lower, y_upper, target_coverage=0.90)

    print("\n90% Prediction Interval Results:")
    print(f"   Target Coverage: {unc_metrics['target_coverage'] * 100:.1f}%")
    print(f"   Empirical PICP:  {unc_metrics['empirical_picp'] * 100:.2f}%")
    print(f"   Coverage Gap:    {unc_metrics['coverage_gap'] * 100:.2f}%")
    print(f"   MPIW (Width):    {unc_metrics['mpiw']:.4f} m3/m3")

    # Check interval validity
    assert len(y_lower) == len(y_test)
    assert np.all(y_lower <= y_upper)

    print("\n---- Uncertainty Pipeline Test Completed Successfully! ----")


if __name__ == "__main__":
    main()
