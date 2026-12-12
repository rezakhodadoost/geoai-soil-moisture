"""
Conformalized Quantile Regression (CQR) module.
Calibrates quantile predictions to guarantee exact statistical coverage (e.g., 90%).
"""

from typing import Dict, Tuple
import numpy as np
from src.models.uncertainty import train_quantile_regressors, predict_intervals


class ConformalQuantileRegressor:
    """
    Conformalized Quantile Regressor wrapper.
    Calibrates interval bounds using a dedicated calibration set.
    """

    def __init__(self, target_coverage: float = 0.90, n_estimators: int = 100, random_state: int = 42):
        self.target_coverage = target_coverage
        self.alpha = 1.0 - target_coverage
        self.n_estimators = n_estimators
        self.random_state = random_state
        self.models: Dict = {}
        self.q_hat: float = 0.0

    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> "ConformalQuantileRegressor":
        """
        Train the underlying lower (alpha/2), median (0.5), and upper (1 - alpha/2) quantile regressors.
        """
        self.models = train_quantile_regressors(
            X_train=X_train,
            y_train=y_train,
            n_estimators=self.n_estimators,
            random_state=self.random_state,
        )
        return self

    def calibrate(self, X_cal: np.ndarray, y_cal: np.ndarray) -> float:
        """
        Compute conformal conformity scores on calibration set and derive the calibration quantile q_hat.
        """
        y_lower, _, y_upper = predict_intervals(self.models, X_cal)

        # Conformity score: how much the true y falls outside the uncalibrated interval
        scores = np.maximum(y_lower - y_cal, y_cal - y_upper)

        n_cal = len(y_cal)
        # Compute the empirical quantile with finite-sample correction
        quantile_idx = int(np.ceil((n_cal + 1) * self.target_coverage)) / n_cal
        quantile_idx = min(1.0, quantile_idx)

        self.q_hat = float(np.quantile(scores, quantile_idx, method="higher"))
        return self.q_hat

    def predict(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Generate calibrated 90% prediction intervals.
        """
        y_lower, y_median, y_upper = predict_intervals(self.models, X)

        # Apply conformal adjustment
        y_lower_calibrated = y_lower - self.q_hat
        y_upper_calibrated = y_upper + self.q_hat

        # Ensure logical ordering
        y_lower_calibrated = np.minimum(y_lower_calibrated, y_upper_calibrated)

        return y_lower_calibrated, y_median, y_upper_calibrated
