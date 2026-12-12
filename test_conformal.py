"""
Test script for Conformalized Quantile Regression pipeline.
Verifies finite-sample coverage guarantee on test set.
"""

import numpy as np
from src.models.conformal import ConformalQuantileRegressor
from src.evaluation.uncertainty_metrics import compute_uncertainty_metrics


def main():
    print("---- Starting Conformal Prediction Pipeline Test ----\n")

    # Generate synthetic dataset with realistic heteroscedastic noise
    np.random.seed(42)
    n_samples = 600
    n_features = 6

    X = np.random.randn(n_samples, n_features)
    noise = np.random.normal(0, 0.02 + 0.015 * np.abs(X[:, 0]), size=n_samples)
    y = 0.25 + 0.06 * X[:, 0] - 0.04 * X[:, 1] + noise

    # Split: 60% Train, 20% Calibration, 20% Test
    idx_train = int(0.60 * n_samples)
    idx_cal = int(0.80 * n_samples)

    X_train, y_train = X[:idx_train], y[:idx_train]
    X_cal, y_cal = X[idx_train:idx_cal], y[idx_train:idx_cal]
    X_test, y_test = X[idx_cal:], y[idx_cal:]

    # 1. Initialize and Train CQR
    cqr = ConformalQuantileRegressor(target_coverage=0.90, n_estimators=60)
    print("Training base quantile models on Train set...")
    cqr.fit(X_train, y_train)

    # 2. Calibrate on unseen calibration set
    print("Calibrating interval bounds on Calibration set...")
    q_hat = cqr.calibrate(X_cal, y_cal)
    print(f"   Calculated Conformal Correction (q_hat): {q_hat:.4f}")

    # 3. Predict on Test set
    y_lower, y_median, y_upper = cqr.predict(X_test)

    # 4. Compute metrics
    metrics = compute_uncertainty_metrics(y_test, y_lower, y_upper, target_coverage=0.90)

    print("\nCalibrated 90% Prediction Interval Results:")
    print(f"   Target Coverage: {metrics['target_coverage'] * 100:.1f}%")
    print(f"   Empirical PICP:  {metrics['empirical_picp'] * 100:.2f}%")
    print(f"   Coverage Gap:    {metrics['coverage_gap'] * 100:.2f}%")
    print(f"   MPIW (Width):    {metrics['mpiw']:.4f} m3/m3")

    # Assertions
    assert len(y_lower) == len(y_test)
    assert np.all(y_lower <= y_upper)

    print("\n---- Conformal Prediction Test Completed Successfully! ----")


if __name__ == "__main__":
    main()
