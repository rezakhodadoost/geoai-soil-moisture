"""
Spatial splitting strategies for avoiding spatial data leakage in soil moisture modeling.
Supports Spatial Block Split and Leave-One-Station-Out (LOSO).
"""

import math
from typing import Iterator, Tuple
import numpy as np
import pandas as pd


def spatial_block_split(
    frame: pd.DataFrame,
    *,
    block_size_m: float,
    x_col: str = "x_m",
    y_col: str = "y_m",
    station_col: str = "station_id",
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Split data into train and test sets using spatial grid blocks.
    Ensures stations and blocks do not leak across sets.
    """
    if frame.empty:
        raise ValueError("DataFrame cannot be empty.")
    if block_size_m <= 0 or not np.isfinite(block_size_m):
        raise ValueError("block_size_m must be a positive finite number.")
    if not (0.0 < test_size < 1.0):
        raise ValueError("test_size must be strictly between 0 and 1.")

    for col in [x_col, y_col, station_col]:
        if col not in frame.columns:
            raise KeyError(f"Missing required column: {col}")

    # Check for missing values in spatial columns
    if frame[station_col].isna().any():
        raise ValueError("station_col cannot contain NaN or missing values.")
    if frame[x_col].isna().any() or frame[y_col].isna().any():
        raise ValueError("Coordinate columns cannot contain NaN values.")

    # Calculate grid block IDs
    bx = np.floor(frame[x_col].to_numpy(dtype=float) / block_size_m).astype(int)
    by = np.floor(frame[y_col].to_numpy(dtype=float) / block_size_m).astype(int)
    block_ids = [f"{x}_{y}" for x, y in zip(bx, by)]

    temp_df = pd.DataFrame(
        {
            "station": frame[station_col].values,
            "block": block_ids,
            "row_pos": np.arange(len(frame)),
        }
    )

    # Ensure each station belongs strictly to one block
    station_block_counts = temp_df.groupby("station")["block"].nunique()
    if (station_block_counts > 1).any():
        bad_stations = station_block_counts[station_block_counts > 1].index.tolist()
        raise ValueError(
            f"Stations cross multiple spatial blocks: {bad_stations}. "
            f"Increase block_size_m or check coordinates."
        )

    unique_blocks = np.array(sorted(list(set(block_ids))))
    n_blocks = len(unique_blocks)
    if n_blocks < 2:
        raise ValueError(
            f"Only {n_blocks} spatial block found. At least 2 blocks are required."
        )

    # Deterministic block selection using random_state
    rng = np.random.default_rng(random_state)
    shuffled_blocks = rng.permutation(unique_blocks)

    n_test_blocks = math.ceil(test_size * n_blocks)
    n_test_blocks = max(1, min(n_test_blocks, n_blocks - 1))

    test_blocks = set(shuffled_blocks[:n_test_blocks])

    is_test = [b in test_blocks for b in block_ids]
    test_indices = np.where(is_test)[0]
    train_indices = np.where(~np.array(is_test))[0]

    return train_indices, test_indices


def leave_one_station_out(
    frame: pd.DataFrame,
    *,
    station_col: str = "station_id",
) -> Iterator[Tuple[str, np.ndarray, np.ndarray]]:
    """
    Yields (station_id, train_indices, test_indices) holding out one station at a time.
    """
    if frame.empty:
        raise ValueError("DataFrame cannot be empty.")
    if station_col not in frame.columns:
        raise KeyError(f"Missing required column: {station_col}")
    if frame[station_col].isna().any():
        raise ValueError("station_col cannot contain NaN or missing values.")

    # Unique stations in stable appearance order
    unique_stations = frame[station_col].drop_duplicates().tolist()
    if len(unique_stations) < 2:
        raise ValueError("At least 2 unique stations are required for LOSO.")

    station_series = frame[station_col].to_numpy()
    row_positions = np.arange(len(frame))

    for st_id in unique_stations:
        is_test = station_series == st_id
        test_idx = row_positions[is_test]
        train_idx = row_positions[~is_test]
        yield st_id, train_idx, test_idx
