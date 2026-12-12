"""
Feature attribution and importance extraction for tree-based models.
"""

from typing import Dict, List, Optional
import numpy as np


def get_lgbm_feature_importance(
    model,
    feature_names: Optional[List[str]] = None,
    importance_type: str = "gain",
) -> List[Dict[str, float]]:
    """
    Extract and rank feature importance from a trained LightGBM model.

    Parameters
    ----------
    model : lightgbm.LGBMRegressor or lightgbm.Booster
        Trained LightGBM model.
    feature_names : list of str, optional
        Human-readable feature names. If None, uses model-provided names or placeholders.
    importance_type : str, default='gain'
        Type of importance: 'gain' (total gains of splits) or 'split' (number of splits).

    Returns
    -------
    list of dict
        Sorted list from most to least important feature, with keys:
        'rank', 'feature', 'importance'.
    """
    # Extract raw importances based on object type
    if hasattr(model, "booster_"):
        raw_importances = model.booster_.feature_importance(importance_type=importance_type)
    elif hasattr(model, "feature_importance"):
        raw_importances = model.feature_importance(importance_type=importance_type)
    elif hasattr(model, "feature_importances_"):
        raw_importances = model.feature_importances_
    else:
        raise AttributeError("Provided model does not expose feature importance attributes.")

    num_features = len(raw_importances)

    if feature_names is None:
        if hasattr(model, "feature_name_"):
            feature_names = list(model.feature_name_)
        else:
            feature_names = [f"feature_{i}" for i in range(num_features)]

    if len(feature_names) != num_features:
        raise ValueError(
            f"Length mismatch: model has {num_features} features, "
            f"but feature_names has {len(feature_names)} items."
        )

    # Sort descending by importance
    sorted_indices = np.argsort(raw_importances)[::-1]

    results = []
    for rank, idx in enumerate(sorted_indices, start=1):
        results.append({
            "rank": rank,
            "feature": str(feature_names[idx]),
            "importance": float(raw_importances[idx]),
        })

    return results
