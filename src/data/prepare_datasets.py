"""Prepare and save processed datasets into data/processed/."""

from pathlib import Path
from iowa_loader import load_iowa_ground_truth
from manitoba_loader import load_manitoba_ground_truth
import pandas as pd


def prepare_all():
    out_dir = Path("data/processed")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Process Iowa Ground Truth
    ia_csv = Path("data/raw/iowa/soil_moisture/SMAPVEX16_IA_PermNet_v0.csv")
    if ia_csv.exists():
        print("Processing Iowa Ground Truth...")
        df_ia = load_iowa_ground_truth(ia_csv)
        df_ia.to_csv(out_dir / "iowa_ground_truth.csv", index=False)
        print(f"Saved: {out_dir / 'iowa_ground_truth.csv'} ({len(df_ia):,} rows)")

    # 2. Process Iowa PALS Airborne
    pals_txt = Path(
        "data/raw/iowa/soil_moisture/SV16I_PLTBSM_PALS_VSM_SFhi_M500_v033_v064_20160814_both.txt"
    )
    if pals_txt.exists():
        print("Processing Iowa PALS Airborne...")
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
            "VSM err": "vsm_error",
        }
        df_pals = pd.read_csv(pals_txt, skipinitialspace=True)
        df_pals.columns = [
            rename_dict.get(col.strip(), col.strip()) for col in df_pals.columns
        ]
        df_pals["npdi"] = (df_pals["tb_v"] - df_pals["tb_h"]) / (
            df_pals["tb_v"] + df_pals["tb_h"]
        )
        df_pals_valid = df_pals.dropna(
            subset=["latitude", "longitude", "tb_v", "tb_h", "vsm"]
        ).copy()
        df_pals_valid.to_csv(out_dir / "iowa_pals_cleaned.csv", index=False)
        print(
            f"Saved: {out_dir / 'iowa_pals_cleaned.csv'} ({len(df_pals_valid):,} rows)"
        )

    # 3. Process Manitoba Ground Truth
    mb_sm = Path(
        "data/raw/manitoba/soil_moisture/SV16M_PSM_SoilMoistureHandheld_Vers3.csv"
    )
    mb_temp = Path(
        "data/raw/manitoba/soil_moisture/SV16M_PSM_SoilCropTemp_Vers3.csv"
    )
    if mb_sm.exists():
        print("Processing Manitoba Ground Truth...")
        df_mb = load_manitoba_ground_truth(mb_sm, mb_temp)
        df_mb.to_csv(out_dir / "manitoba_ground_truth.csv", index=False)
        print(f"Saved: {out_dir / 'manitoba_ground_truth.csv'} ({len(df_mb):,} rows)")


if __name__ == "__main__":
    prepare_all()
