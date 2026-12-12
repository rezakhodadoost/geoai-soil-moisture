"""Inspect LightGBM feature importance on a reproducible synthetic dataset."""

import numpy as np
from sklearn.model_selection import train_test_split

from src.models.boosting_regressors import train_lightgbm


def main() -> None:
    """Train LightGBM and print its built-in feature importance."""
    rng = np.random.default_rng(42)
    n_samples = 250
    n_features = 9

    X = rng.normal(size=(n_samples, n_features))
    noise = rng.normal(0, 0.02, size=n_samples)

    y = np.clip(
        0.20
        + 0.08 * X[:, 0]
        - 0.05 * X[:, 1] ** 2
        + 0.06 * np.sin(X[:, 2])
        + 0.04 * X[:, 3] * X[:, 4]
        + noise,
        0.05,
        0.45,
    )

    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    model = train_lightgbm(X_train, y_train)

    names = [f"feature_{i}" for i in range(n_features)]
    importances = model.feature_importances_
    ranked = sorted(zip(names, importances), key=lambda item: item[1], reverse=True)

    print("---- LightGBM Built-in Feature Importance ----")
    print("Note: synthetic data; feature names are placeholders.\n")
    print(f"{'Rank':<6} {'Feature':<15} {'Importance':>12}")
    print("-" * 35)

    for rank, (name, importance) in enumerate(ranked, start=1):
        print(f"{rank:<6} {name:<15} {importance:>12}")


if __name__ == "__main__":
    main()
