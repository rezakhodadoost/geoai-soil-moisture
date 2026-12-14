"""Iowa ground station data loader and preprocessor for SMAPVEX16-Iowa."""

import re
from pathlib import Path
import pandas as pd


def load_iowa_ground_truth(file_path: str | Path) -> pd.DataFrame:
    """Load and reshape SMAPVEX16-Iowa ground network CSV into long format.

    Parameters
    ----------
    file_path : str | Path
        Path to SMAPVEX16_IA_PermNet_v0.csv.

    Returns
    -------
    pd.DataFrame
        Tidy DataFrame with columns: [datetime, station_id, sm5, st5, p1, p2].
    """
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Ground truth file not found: {path}")

    # Read raw CSV
    df_raw = pd.read_csv(path)

    # Strip whitespace from column names
    df_raw.columns = [col.strip() for col in df_raw.columns]

    # Drop empty trailing column if present
    df_raw = df_raw.loc[:, [col for col in df_raw.columns if col]]

    # Row 0 contains Station IDs (1.0 to 15.0)
    station_id_row = df_raw.iloc[0]
    data_rows = df_raw.iloc[1:].copy()

    # Time columns
    time_cols = ["Yr", "Mo", "Day", "Hr", "Min"]
    for col in time_cols:
        data_rows[col] = pd.to_numeric(data_rows[col], errors="coerce").astype(int)

    data_rows["datetime"] = pd.to_datetime(
        data_rows["Yr"].astype(str)
        + "-"
        + data_rows["Mo"].astype(str).str.zfill(2)
        + "-"
        + data_rows["Day"].astype(str).str.zfill(2)
        + " "
        + data_rows["Hr"].astype(str).str.zfill(2)
        + ":"
        + data_rows["Min"].astype(str).str.zfill(2)
    )

    records = []
    # Identify SM5 columns: SM5, SM5.1, ..., SM5.14
    sm5_cols = [c for c in data_rows.columns if re.match(r"^SM5(\.\d+)?$", c)]

    for col in sm5_cols:
        suffix = col.replace("SM5", "")
        st_col = f"ST5{suffix}"
        p1_col = f"P_1{suffix}"
        p2_col = f"P_2{suffix}"

        # Station ID from row 0
        raw_station_id = station_id_row[col]
        try:
            station_id = int(float(raw_station_id))
        except (ValueError, TypeError):
            station_id = suffix.replace(".", "") or 1

        sub_df = pd.DataFrame(
            {
                "datetime": data_rows["datetime"],
                "station_id": station_id,
                "sm5": pd.to_numeric(data_rows[col], errors="coerce"),
                "st5": (
                    pd.to_numeric(data_rows[st_col], errors="coerce")
                    if st_col in data_rows.columns
                    else None
                ),
                "p1": (
                    pd.to_numeric(data_rows[p1_col], errors="coerce")
                    if p1_col in data_rows.columns
                    else None
                ),
                "p2": (
                    pd.to_numeric(data_rows[p2_col], errors="coerce")
                    if p2_col in data_rows.columns
                    else None
                ),
            }
        )
        records.append(sub_df)

    tidy_df = pd.concat(records, ignore_index=True)

    # Filter out missing or physically implausible soil moisture values (<0 or >1)
    tidy_df = tidy_df.dropna(subset=["sm5"])
    tidy_df = tidy_df[(tidy_df["sm5"] >= 0.0) & (tidy_df["sm5"] <= 1.0)]

    tidy_df = tidy_df.sort_values(by=["datetime", "station_id"]).reset_index(
        drop=True
    )
    return tidy_df


if __name__ == "__main__":
    sample_path = Path("data/raw/iowa/soil_moisture/SMAPVEX16_IA_PermNet_v0.csv")
    if sample_path.exists():
        df = load_iowa_ground_truth(sample_path)
        print("Successfully reshaped Iowa Ground Truth:")
        print(f"Total valid records: {len(df):,}")
        print(f"Unique stations: {df['station_id'].nunique()}")
        print(f"Date range: {df['datetime'].min()} to {df['datetime'].max()}")
        print("\nFirst 5 rows:")
        print(df.head())
    else:
        print(f"Path not found: {sample_path}")



"""Iowa ground station and PALS airborne data loader for SMAPVEX16-Iowa."""

from pathlib import Path
import re
import numpy as np
import pandas as pd


def load_iowa_ground_truth(file_path: str | Path) -> pd.DataFrame:
    """Load and reshape SMAPVEX16-Iowa ground network CSV into long format."""
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Ground truth file not found: {path}")

    df_raw = pd.read_csv(path)
    df_raw.columns = [col.strip() for col in df_raw.columns]
    df_raw = df_raw.loc[:, [col for col in df_raw.columns if col]]

    station_id_row = df_raw.iloc[0]
    data_rows = df_raw.iloc[1:].copy()

    time_cols = ["Yr", "Mo", "Day", "Hr", "Min"]
    for col in time_cols:
        data_rows[col] = pd.to_numeric(data_rows[col], errors="coerce").astype(
            int
        )

    data_rows["datetime"] = pd.to_datetime(
        data_rows["Yr"].astype(str)
        + "-"
        + data_rows["Mo"].astype(str).str.zfill(2)
        + "-"
        + data_rows["Day"].astype(str).str.zfill(2)
        + " "
        + data_rows["Hr"].astype(str).str.zfill(2)
        + ":"
        + data_rows["Min"].astype(str).str.zfill(2)
    )

    records = []
    sm5_cols = [c for c in data_rows.columns if re.match(r"^SM5(\.\d+)?$", c)]

    for col in sm5_cols:
        suffix = col.replace("SM5", "")
        st_col = f"ST5{suffix}"
        p1_col = f"P_1{suffix}"
        p2_col = f"P_2{suffix}"

        raw_station_id = station_id_row[col]
        try:
            station_id = int(float(raw_station_id))
        except (ValueError, TypeError):
            station_id = suffix.replace(".", "") or 1

        sub_df = pd.DataFrame(
            {
                "datetime": data_rows["datetime"],
                "station_id": station_id,
                "sm5": pd.to_numeric(data_rows[col], errors="coerce"),
                "st5": (
                    pd.to_numeric(data_rows[st_col], errors="coerce")
                    if st_col in data_rows.columns
                    else None
                ),
                "p1": (
                    pd.to_numeric(data_rows[p1_col], errors="coerce")
                    if p1_col in data_rows.columns
                    else None
                ),
                "p2": (
                    pd.to_numeric(data_rows[p2_col], errors="coerce")
                    if p2_col in data_rows.columns
                    else None
                ),
            }
        )
        records.append(sub_df)

    tidy_df = pd.concat(records, ignore_index=True)
    tidy_df = tidy_df.dropna(subset=["sm5"])
    tidy_df = tidy_df[(tidy_df["sm5"] >= 0.0) & (tidy_df["sm5"] <= 1.0)]
    tidy_df = tidy_df.sort_values(by=["datetime", "station_id"]).reset_index(
        drop=True
    )
    return tidy_df


def inspect_pals_file(file_path: str | Path) -> pd.DataFrame:
    """Inspect and load PALS airborne data file."""
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"PALS file not found: {path}")

    # PALS files are typically whitespace-delimited with header
    df_pals = pd.read_csv(path, sep=r"\s+", comment="#")
    return df_pals


if __name__ == "__main__":
    ground_path = Path("data/raw/iowa/soil_moisture/SMAPVEX16_IA_PermNet_v0.csv")
    pals_path = Path(
        "data/raw/iowa/soil_moisture/SV16I_PLTBSM_PALS_VSM_SFhi_M500_v033_v064_20160814_both.txt"
    )

    if not pals_path.exists():
        # Fallback check if it's placed directly under data/raw/iowa/
        pals_alt = Path(
            "data/raw/iowa/SV16I_PLTBSM_PALS_VSM_SFhi_M500_v033_v064_20160814_both.txt"
        )
        if pals_alt.exists():
            pals_path = pals_alt

    print(f"Loading PALS from: {pals_path}")
    if pals_path.exists():
        df_pals = inspect_pals_file(pals_path)
        print(f"PALS shape: {df_pals.shape}")
        print("PALS columns:")
        print(df_pals.columns.tolist())
        print("\nPALS first 3 rows:")
        print(df_pals.head(3))
    else:
        print(f"PALS file not found at: {pals_path}")
