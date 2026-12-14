"""PALS airborne dataset loader and feature processor for SMAPVEX16-Iowa."""

from pathlib import Path
import numpy as np
import pandas as pd


def load_pals_data(file_path: str | Path) -> pd.DataFrame:
    """Load and clean PALS airborne active/passive microwave observations.

    Parameters
    ----------
    file_path : str | Path
        Path to PALS text file.

    Returns
    -------
    pd.DataFrame
        Clean DataFrame containing spatial coordinates, microwave observations,
        and land surface physical parameters.
    """
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"PALS file not found: {path}")

    # Read whitespace-delimited file
    df = pd.read_csv(path, sep=r"\s+", comment="#")

    # Clean trailing commas from column names
    df.columns = [col.replace(",", "").strip() for col in df.columns]

    # Handle the duplicate 'VSM' column (the last one was split as 'VSM', 'err')
    if "err" in df.columns:
        # Columns were parsed as: ..., 'VSM', 'err' for 'VSM err'
        cols = list(df.columns)
        if cols[-2:] == ["VSM", "err"]:
            cols[-2] = "vsm_retrieved"
            cols[-1] = "vsm_error"
            df.columns = cols

    # Rename to clean standard snake_case names
    rename_dict = {
        "Date": "date",
        "SecUTC": "sec_utc",
        "Row": "grid_row",
        "Col": "grid_col",
        "Lat": "latitude",
        "Lon": "longitude",
        "VSM": "vsm",
        "TAV": "tb_v",
        "TAH": "tb_h",
        "Tsoil": "t_soil",
        "Tveg": "t_veg",
        "VWC": "vwc",
        "LC": "land_cover",
        "S%": "sand_pct",
        "C%": "clay_pct",
    }
    df = df.rename(columns=rename_dict)

    # Cast numeric columns
    numeric_cols = [
        "latitude",
        "longitude",
        "vsm",
        "tb_v",
        "tb_h",
        "t_soil",
        "t_veg",
        "vwc",
        "sand_pct",
        "clay_pct",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Remove invalid physical values (fill values like -9999 or NaN in target)
    df = df.dropna(subset=["vsm", "tb_v", "tb_h", "latitude", "longitude"])
    df = df[(df["vsm"] >= 0.0) & (df["vsm"] <= 1.0)]
    df = df[(df["tb_v"] > 50.0) & (df["tb_v"] < 350.0)]
    df = df[(df["tb_h"] > 50.0) & (df["tb_h"] < 350.0)]

    # Compute Normalized Polarization Difference Index (NPDI) as an Active/Passive feature
    df["npdi"] = (df["tb_v"] - df["tb_h"]) / (df["tb_v"] + df["tb_h"])

    return df.reset_index(drop=True)


if __name__ == "__main__":
    pals_file = Path(
        "data/raw/iowa/soil_moisture/SV16I_PLTBSM_PALS_VSM_SFhi_M500_v033_v064_20160814_both.txt"
    )
    if pals_file.exists():
        df_pals = load_pals_data(pals_file)
        print("Successfully loaded and cleaned PALS dataset:")
        print(f"Total samples: {len(df_pals):,}")
        print(f"Latitude range: [{df_pals['latitude'].min():.4f}, {df_pals['latitude'].max():.4f}]")
        print(f"Longitude range: [{df_pals['longitude'].min():.4f}, {df_pals['longitude'].max():.4f}]")
        print(f"VSM mean: {df_pals['vsm'].mean():.4f} (std: {df_pals['vsm'].std():.4f})")
        print("\nExtracted features:", [c for c in df_pals.columns if c not in ["date", "sec_utc"]])
        print("\nFirst 3 rows:")
        print(df_pals[["latitude", "longitude", "tb_v", "tb_h", "npdi", "vsm"]].head(3))
    else:
        print(f"File not found: {pals_file}")
