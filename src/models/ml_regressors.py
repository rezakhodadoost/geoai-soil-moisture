"""
Machine Learning Regressors for Soil Moisture Estimation.
Includes Baseline (Linear Regression) and Tree-Based Ensembles (Random Forest).
"""

from typing import Dict, Any
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor


def train_linear_baseline(
    X_train: np.ndarray, 
    y_train: np.ndarray
) -> LinearRegression:
    """
    Fits an ordinary least squares linear regression as the lower baseline.
    """
    model = LinearRegression()
    model.fit(X_train, y_train)
    return model


def train_random_forest(
    X_train: np.ndarray, 
    y_train: np.ndarray,
    n_estimators: int = 100,
    random_state: int = 42
) -> RandomForestRegressor:
    """
    Fits a Random Forest Regressor for non-linear benchmark comparison.
    """
    rf = RandomForestRegressor(
        n_estimators=n_estimators,
        random_state=random_state,
        n_jobs=-1
    )
    rf.fit(X_train, y_train)
    return rf
