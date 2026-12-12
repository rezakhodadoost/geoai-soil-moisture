"""
Test script for feature attribution module.
"""

import os
# Prevent OpenBLAS thread allocation issues on Windows
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
from src.models.boosting_regressors import train_lightgbm
from src.evaluation.feature_attribution import get_lgbm_feature_importance


def generate_synthetic_data(n_samples: int = 400, n_features: int = 8, random_state: int = 42):
    rng = np.random.RandomState(random_state)
    X = rng.randn(n_samples, n_features)
    # Target strongly depends on feature_0 and feature_1, weakly on others
    y = 0.5 * X[:, 0] - 0.3 * X[:, 1] + 0.05 * rng.randn(n_samples)
    return X, y


def main():
    print("---- Testing Feature Attribution Module ----")
    X, y = generate_synthetic_data()

    feature_names = [
        "VV_sigma0", "VH_sigma0", "NDVI", "LST",
        "Soil_Clay", "Soil_Sand", "Incidence_Angle", "Elevation"
    ]

    print("Training LightGBM model...")
    model = train_lightgbm(X, y)

    for importance_type in ("gain", "split"):
        print(f"\n--- Feature Importance ({importance_type.title()}) ---")

        importance_rows = get_lgbm_feature_importance(
            model,
            feature_names=feature_names,
            importance_type=importance_type,
        )

        print(f"{'Rank':<6} {'Feature':<20} {'Importance':<15}")
        print("-" * 45)

        for row in importance_rows:
            print(
                f"{row['rank']:<6} "
                f"{row['feature']:<20} "
                f"{row['importance']:<15.2f}"
            )

    print("\nFeature attribution executed successfully!")


if __name__ == "__main__":
    main()
