
"""
Independent test runner to verify model training, prediction, and integration
with spatial splitting and evaluation metrics.
"""

import numpy as np
import pandas as pd

from src.models.ml_regressors import (
    train_linear_baseline,
    train_random_forest,
)
from src.evaluation.regression_metrics import compute_regression_metrics
from src.data.spatial_split import spatial_block_split


print("---- Starting Model Pipeline Test ----\n")

# 1. Generate synthetic features (X) and soil moisture target (y)
np.random.seed(42)

n_samples = 100
n_features = 9
n_stations = 10

X = np.random.uniform(low=0.1, high=1.0, size=(n_samples, n_features))

y = (
    0.2 * X[:, 0]
    + 0.15 * X[:, 1]
    + np.random.normal(0, 0.02, size=n_samples)
)
y = np.clip(y, 0.05, 0.45)

# 2. Create synthetic spatial information
# Each station is located in a separate spatial block.
station_ids = np.repeat(
    [f"S{i + 1}" for i in range(n_stations)],
    n_samples // n_stations
)

station_x = np.repeat(
    np.arange(n_stations) * 1000,
    n_samples // n_stations
)

station_y = np.full(n_samples, 100)

spatial_frame = pd.DataFrame({
    "station_id": station_ids,
    "x_m": station_x,
    "y_m": station_y,
})

# 3. Spatial Block Split
train_indices, test_indices = spatial_block_split(
    spatial_frame,
    block_size_m=500,
    test_size=0.2,
    random_state=42,
)

X_train = X[train_indices]
X_test = X[test_indices]

y_train = y[train_indices]
y_test = y[test_indices]

print("Spatial Split Results:")
print(f"   Training samples: {len(train_indices)}")
print(f"   Testing samples: {len(test_indices)}")
print(
    f"   Training stations: "
    f"{spatial_frame.iloc[train_indices]['station_id'].nunique()}"
)
print(
    f"   Testing stations: "
    f"{spatial_frame.iloc[test_indices]['station_id'].nunique()}"
)
print()

# 4. Train Baseline (Linear Regression)
lr_model = train_linear_baseline(X_train, y_train)
lr_preds = lr_model.predict(X_test)
lr_metrics = compute_regression_metrics(y_test, lr_preds)

print("Linear Baseline Metrics:")
print(f"   RMSE: {lr_metrics['rmse']:.4f}")
print(f"   Pearson r: {lr_metrics['pearson_r']:.4f}")
print(f"   ubRMSE: {lr_metrics['ub_rmse']:.4f}\n")

# 5. Train Benchmark (Random Forest)
rf_model = train_random_forest(
    X_train,
    y_train,
    n_estimators=50,
)
rf_preds = rf_model.predict(X_test)
rf_metrics = compute_regression_metrics(y_test, rf_preds)

print("Random Forest Metrics:")
print(f"   RMSE: {rf_metrics['rmse']:.4f}")
print(f"   Pearson r: {rf_metrics['pearson_r']:.4f}")
print(f"   ubRMSE: {rf_metrics['ub_rmse']:.4f}\n")

print("---- Model Pipeline Test Completed Successfully! ----")
