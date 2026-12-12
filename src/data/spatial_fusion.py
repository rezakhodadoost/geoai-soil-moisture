"""
Multimodal Spatial Fusion module for Soil Moisture Estimation.
Integrates Active radar (Sentinel-1), Passive radiometry (SMAP),
Optical/Thermal (Landsat/MODIS), and Static physical soil properties (SoilGrids).
"""

from typing import Dict, List, Optional
import numpy as np
import pandas as pd


class MultimodalDataFusion:
    """
    Handles feature alignment, cleaning, and table fusion across all modalities.
    """

    def __init__(self, target_column: str = "soil_moisture"):
        self.target_column = target_column
        # Base feature groups corresponding to the project multimodal framework
        self.active_features = ["sigma_vh", "sigma_vv", "vh_vv_ratio"]
        self.passive_features = ["brightness_temp_h", "brightness_temp_v"]
        self.optical_features = ["ndvi", "lst"]
        self.static_physical_features = [
            "clay_content",
            "sand_content",
            "organic_carbon",
            "bulk_density",
        ]

    def engineer_radar_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Derive standard SAR polarimetric cross-ratio (VH / VV) if not present.
        """
        data = df.copy()
        if (
            "sigma_vh" in data.columns
            and "sigma_vv" in data.columns
            and "vh_vv_ratio" not in data.columns
        ):
            # Compute cross-ratio with small epsilon to prevent division by zero
            data["vh_vv_ratio"] = data["sigma_vh"] / (data["sigma_vv"] + 1e-7)
        return data

    def assemble_multimodal_dataset(
        self,
        active_df: pd.DataFrame,
        passive_df: Optional[pd.DataFrame] = None,
        optical_df: Optional[pd.DataFrame] = None,
        soilgrids_df: Optional[pd.DataFrame] = None,
        on_keys: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """
        Merge all multimodal data streams on spatial coordinates and timestamp.
        Default alignment keys: ['station_id', 'date'] or spatial coordinates ['lat', 'lon'].
        """
        if on_keys is None:
            on_keys = ["station_id", "date"]

        merged_df = active_df.copy()

        # Merge Passive radiometry branch
        if passive_df is not None:
            merged_df = pd.merge(merged_df, passive_df, on=on_keys, how="inner")

        # Merge Optical / Thermal branch (NDVI, LST)
        if optical_df is not None:
            merged_df = pd.merge(merged_df, optical_df, on=on_keys, how="inner")

        # Merge Static SoilGrids properties (Plan B insurance features)
        if soilgrids_df is not None:
            soil_keys = [k for k in on_keys if k != "date"]
            merged_df = pd.merge(
                merged_df, soilgrids_df, on=soil_keys if soil_keys else None, how="left"
            )

        # Apply feature engineering
        merged_df = self.engineer_radar_features(merged_df)

        return merged_df

    def clean_and_validate(
        self, df: pd.DataFrame, physical_limits: tuple = (0.01, 0.65)
    ) -> pd.DataFrame:
        """
        Filter out unphysical sensor values and remove records containing NaNs.
        Soil moisture valid volumetric bounds: [0.01, 0.65] m^3/m^3.
        """
        clean_df = df.copy()

        if self.target_column in clean_df.columns:
            low, high = physical_limits
            mask = (clean_df[self.target_column] >= low) & (
                clean_df[self.target_column] <= high
            )
            clean_df = clean_df[mask]

        clean_df = clean_df.dropna().reset_index(drop=True)
        return clean_df

    def extract_feature_matrix(
        self, df: pd.DataFrame
    ) -> Dict[str, np.ndarray]:
        """
        Extract feature matrix X and target vector y as NumPy arrays.
        """
        all_features = (
            self.active_features
            + self.passive_features
            + self.optical_features
            + self.static_physical_features
        )

        available_features = [col for col in all_features if col in df.columns]

        X = df[available_features].to_numpy(dtype=np.float32)
        y = (
            df[self.target_column].to_numpy(dtype=np.float32)
            if self.target_column in df.columns
            else None
        )

        return {
            "X": X,
            "y": y,
            "feature_names": available_features,
            "spatial_metadata": (
                df[["station_id", "lat", "lon"]]
                if {"station_id", "lat", "lon"}.issubset(df.columns)
                else None
            ),
        }
