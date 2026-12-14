"""Manitoba ground truth loader and processor for SMAPVEX16-Manitoba.

Target domain data handling for cross-site transferability analysis.
"""

from pathlib import Path
import pandas as pd
import numpy as np


def load_manitoba_ground_truth(
    moisture_path: str | Path,
    temp_path: str | Path | None = None
) -> pd.DataFrame:
    """Load, clean, and aggregate Manitoba handheld probe measurements.

    Parameters
    ----------
    moisture_path : str | Path
        Path to SV16M_PSM_SoilMoistureHandheld_Vers3.csv.
    temp_path : str | Path, optional
        Path to SV16M_PSM_SoilCropTemp_Vers3.csv.

    Returns
    -------
    pd.DataFrame
        Cleaned and aggregated dataframe with timestamp, site_id, and soil moisture.
    """
    m_path = Path(moisture_path)
    if not m_path.is_file():
        raise FileNotFoundError(f"Moisture file not found: {m_path}")

    # Load soil moisture probe observations
    df_sm = pd.read_csv(m_path)
    df_sm.columns = [col.strip().lower() for col in df_sm.columns]

    # Convert timestamps
    df_sm["timestamp"] = pd.to_datetime(df_sm["timestamp"], errors="coerce")
    df_sm["soil_moisture"] = pd.to_numeric(df_sm["soil_moisture"], errors="coerce")

    # Filter invalid physical ranges (0 to 1 m3/m3) and NaNs
    df_sm = df_sm.dropna(subset=["timestamp", "site_id", "soil_moisture"])
    df_sm = df_sm[(df_sm["soil_moisture"] >= 0.0) & (df_sm["soil_moisture"] <= 1.0)]

    # Aggregate handheld probe replicates (Top, Middle, Bottom) to field/site average
    df_sm_agg = (
        df_sm.groupby(["site_id", pd.Grouper(key="timestamp", freq="h")])
        .agg(
            soil_moisture_mean=("soil_moisture", "mean"),
            soil_moisture_std=("soil_moisture", "std"),
            n_measurements=("soil_moisture", "count"),
        )
        .reset_index()
    )

    # Optionally merge with temperature if available
    if temp_path is not None:
        t_path = Path(temp_path)
        if t_path.is_file():
            df_temp = pd.read_csv(t_path)
            df_temp.columns = [col.strip().lower() for col in df_temp.columns]
            
            # Remove placeholder row (e.g., site_id 999-99)
            df_temp = df_temp[df_temp["site_id"].astype(str).str.strip() != "999-99"].copy()
            df_temp["start_time"] = pd.to_datetime(df_temp["start_time"], errors="coerce")
            df_temp = df_temp.dropna(subset=["start_time", "site_id"])
            
            # Numeric conversion for temperatures
            temp_cols = ["soil_temp_5", "soil_temp_10", "sun_veg_temp", "shade_veg_temp"]
            for col in temp_cols:
                if col in df_temp.columns:
                    df_temp[col] = pd.to_numeric(df_temp[col], errors="coerce")
                    # Replace 99.9 or 999 with NaN
                    df_temp.loc[df_temp[col] >= 90.0, col] = np.nan

            df_temp_agg = (
                df_temp.groupby(["site_id", pd.Grouper(key="start_time", freq="h")])
                .mean(numeric_only=True)
                .reset_index()
                .rename(columns={"start_time": "timestamp"})
            )

            # Merge on site_id and hourly timestamp
            df_sm_agg = pd.merge(df_sm_agg, df_temp_agg, on=["site_id", "timestamp"], how="left")

    return df_sm_agg.sort_values(by=["timestamp", "site_id"]).reset_index(drop=True)


if __name__ == "__main__":
    sm_file = Path("data/raw/manitoba/soil_moisture/SV16M_PSM_SoilMoistureHandheld_Vers3.csv")
    temp_file = Path("data/raw/manitoba/soil_moisture/SV16M_PSM_SoilCropTemp_Vers3.csv")

    if sm_file.exists():
        df_mb = load_manitoba_ground_truth(sm_file, temp_file)
        print("Successfully loaded Manitoba Ground Truth:")
        print(f"Total aggregated records: {len(df_mb):,}")
        print(f"Unique sites: {df_mb['site_id'].nunique()}")
        print(f"Date range: {df_mb['timestamp'].min()} to {df_mb['timestamp'].max()}")
        print(f"Soil moisture mean: {df_mb['soil_moisture_mean'].mean():.4f} (std: {df_mb['soil_moisture_mean'].std():.4f})")
        print("\nFirst 5 rows:")
        print(df_mb.head(5))
    else:
        print(f"File not found: {sm_file}")
