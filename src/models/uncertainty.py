"""
Uncertainty Quantification Module using Quantile Regression.
Predicts lower bound (q=0.05), median (q=0.50), and upper bound (q=0.95)
to construct 90% prediction intervals for soil moisture estimation.
"""

from typing import Dict, Tuple
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor


def train_quantile_regressors(
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_estimators: int = 100,
    random_state: int = 42
) -> Dict[str, GradientBoostingRegressor]:
    """
    Train three Gradient Boosting models targeting 5th, 50th, and 95th percentiles.

    Parameters
    ----------
    X_train : np.ndarray
        Training feature matrix of shape (n_samples, n_features).
    y_train : np.ndarray
        Target soil moisture vector of shape (n_samples,).
    n_estimators : int, default=100
        Number of boosting stages.
    random_state : int, default=42
        Seed for reproducibility.

    Returns
    -------
    Dict[str, GradientBoostingRegressor]
        Dictionary holding trained models: 'lower' (0.05), 'median' (0.50), 'upper' (0.95).
    """
    quantiles = {
        "lower": 0.05,
        "median": 0.50,
        "upper": 0.95
    }
    trained_models = {}

    for name, q in quantiles.items():
        reg = GradientBoostingRegressor(
            loss="quantile",
            alpha=q,
            n_estimators=n_estimators,
            max_depth=4,
            random_state=random_state
        )
        reg.fit(X_train, y_train)
        trained_models[name] = reg

    return trained_models


def predict_intervals(
    models: Dict[str, GradientBoostingRegressor],
    X: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate 90% prediction intervals and point predictions.

    Parameters
    ----------
    models : Dict[str, GradientBoostingRegressor]
        Fitted quantile regression models.
    X : np.ndarray
        Input feature matrix of shape (n_samples, n_features).

    Returns
    -------
    Tuple[np.ndarray, np.ndarray, np.ndarray]
        (y_lower, y_median, y_upper) bounds for each sample.
    """
    y_lower = models["lower"].predict(X)
    y_median = models["median"].predict(X)
    y_upper = models["upper"].predict(X)

    # Sort the three quantile predictions to prevent crossing.
    quantile_predictions = np.sort(
        np.vstack((y_lower, y_median, y_upper)),
        axis=0,
    )
    y_lower, y_median, y_upper = quantile_predictions

    return y_lower, y_median, y_upper
