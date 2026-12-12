"""
Test script for verifying Multimodal Data Fusion functionality.
"""

import numpy as np
import pandas as pd
from src.data.spatial_fusion import MultimodalDataFusion

# 1. Simulate Active Radar branch (Sentinel-1 SAR)
active_data = pd.DataFrame({
    "station_id": ["ST_01", "ST_02", "ST_03"],
    "date": ["2026-06-01", "2026-06-01", "2026-06-01"],
    "lat": [42.1, 42.5, 42.9],
    "lon": [-93.5, -93.8, -94.1],
    "sigma_vh": [0.03, 0.05, 0.02],
    "sigma_vv": [0.12, 0.15, 0.10],
    "soil_moisture": [0.22, 0.35, 0.15],
})

# 2. Simulate Optical/Thermal branch (NDVI, LST)
optical_data = pd.DataFrame({
    "station_id": ["ST_01", "ST_02", "ST_03"],
    "date": ["2026-06-01", "2026-06-01", "2026-06-01"],
    "ndvi": [0.65, 0.78, 0.45],
    "lst": [298.5, 295.2, 302.1],
})

# 3. Simulate Static SoilGrids physical features (Plan B prior)
soilgrids_data = pd.DataFrame({
    "station_id": ["ST_01", "ST_02", "ST_03"],
    "clay_content": [25.0, 32.0, 18.0],
    "sand_content": [45.0, 35.0, 60.0],
    "organic_carbon": [15.0, 22.0, 10.0],
    "bulk_density": [1.35, 1.28, 1.45],
})

# 4. Execute multimodal fusion workflow
print("---- Starting Multimodal Data Fusion Test ----\n")
fusion = MultimodalDataFusion(target_column="soil_moisture")

merged = fusion.assemble_multimodal_dataset(
    active_df=active_data,
    optical_df=optical_data,
    soilgrids_df=soilgrids_data,
    on_keys=["station_id", "date"],
)

cleaned = fusion.clean_and_validate(merged)
matrix_dict = fusion.extract_feature_matrix(cleaned)

print("Merged DataFrame shape:", cleaned.shape)
print("Extracted Features:", matrix_dict["feature_names"])
print("Feature Matrix (X) shape:", matrix_dict["X"].shape)
print("Target Vector (y) shape:", matrix_dict["y"].shape)
print("\n---- Data Fusion Test Completed Successfully! ----")
