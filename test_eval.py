"""
Independent test script for evaluating performance metrics.
"""

import numpy as np

# Import evaluation modules from the src package
from src.evaluation.regression_metrics import compute_regression_metrics
from src.evaluation.spatial_metrics import compute_spatial_event_metrics
from src.evaluation.uncertainty_metrics import compute_uncertainty_metrics

# 1. Generate synthetic dummy data for testing
# Soil moisture values typically range between 0.05 and 0.50 m^3/m^3
y_true = np.array([0.08, 0.12, 0.25, 0.35, 0.05, 0.18, 0.40, 0.09])  # Ground truth observations
y_pred = np.array([0.09, 0.11, 0.22, 0.31, 0.07, 0.20, 0.38, 0.08])  # Model predictions

# Define lower and upper bounds for 90% prediction intervals
lower_bound = y_pred - 0.04
upper_bound = y_pred + 0.04

print("---- Starting Performance Test ----\n")

# 2. Run continuous regression metrics (RMSE, Bias, Pearson r, KGE)
reg_results = compute_regression_metrics(y_true, y_pred)
print("1. Regression Metrics:")
for metric, val in reg_results.items():
    print(f"   {metric}: {val}")

# 3. Run spatial extreme event metrics (Dice, IoU, CSI for drought threshold)
# 30th percentile used as the drought event threshold
spatial_results = compute_spatial_event_metrics(
    y_true, y_pred, percentile=30.0, event_type="drought"
)
print("\n2. Spatial Event & Dice Metrics:")
for metric, val in spatial_results.items():
    print(f"   {metric}: {val}")

# 4. Run uncertainty quantification metrics (PICP, MPIW)
unc_results = compute_uncertainty_metrics(
    y_true, lower_bound, upper_bound, target_coverage=0.90
)
print("\n3. Uncertainty Interval Metrics:")
for metric, val in unc_results.items():
    print(f"   {metric}: {val}")

print("\n---- Test Completed Successfully! ----")
