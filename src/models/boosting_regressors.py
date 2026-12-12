"""Gradient boosting regression models."""

from typing import Any

import numpy as np
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor


def train_xgboost(
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_estimators: int = 300,
    max_depth: int = 5,
    learning_rate: float = 0.05,
    random_state: int = 42,
) -> Any:
    """Fit and return an XGBoost regressor."""
    model = XGBRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        objective="reg:squarederror",
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(X_train, np.asarray(y_train).ravel())
    return model


def train_lightgbm(
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_estimators: int = 300,
    max_depth: int = 5,
    learning_rate: float = 0.05,
    random_state: int = 42,
) -> Any:
    """Fit and return a LightGBM regressor."""
    model = LGBMRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        random_state=random_state,
        n_jobs=-1,
        verbosity=-1,
    )
    model.fit(X_train, np.asarray(y_train).ravel())
    return model
