from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Project paths configuration
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "manitoba_ground_truth.csv"
OUTPUT_PATH = (
    PROJECT_ROOT
    / "reports"
    / "products"
    / "manitoba_station_moisture_distribution.png"
)

# Column names and visualization parameters
SITE_COL = "site_id"
MOISTURE_COL = "soil_moisture_mean"
NUM_REPRESENTATIVE_SITES = 25  # Number of representative sites selected for plot clarity


def main():
    print("--- [1/3] Generating In-situ Site Distribution Figure (SMAPVEX16-Manitoba) ---")

    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Input file not found at: {DATA_PATH}")

    # Load and clean ground truth data
    df = pd.read_csv(DATA_PATH)
    df[MOISTURE_COL] = pd.to_numeric(df[MOISTURE_COL], errors="coerce")
    df = df.dropna(subset=[SITE_COL, MOISTURE_COL])
    df = df[df[MOISTURE_COL].between(0.0, 1.0)]

    # Compute per-site summary statistics
    site_stats = (
        df.groupby(SITE_COL)[MOISTURE_COL]
        .agg(
            Count="count",
            Median="median",
            Q25=lambda x: x.quantile(0.25),
            Q75=lambda x: x.quantile(0.75),
        )
        .reset_index()
    )

    # Filter sites with sufficient observation counts (minimum 5 samples)
    valid_sites = site_stats[site_stats["Count"] >= 5].sort_values("Median")

    if len(valid_sites) > NUM_REPRESENTATIVE_SITES:
        # Uniformly sample across the moisture gradient from driest to wettest
        indices = np.linspace(
            0, len(valid_sites) - 1, NUM_REPRESENTATIVE_SITES, dtype=int
        )
        selected_sites_df = valid_sites.iloc[indices]
    else:
        selected_sites_df = valid_sites

    selected_site_ids = selected_sites_df[SITE_COL].tolist()
    box_data = [
        df[df[SITE_COL] == site][MOISTURE_COL].values
        for site in selected_site_ids
    ]

    print(f"--- [2/3] Plotting {len(selected_site_ids)} Selected Representative Sites ---")

    # Render standardized publication-ready boxplot
    fig, ax = plt.subplots(figsize=(15, 6), dpi=300)

    ax.boxplot(
        box_data,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "#b30000", "linewidth": 2},
        boxprops={
            "facecolor": "#dceaf7",
            "edgecolor": "#1f4e78",
            "linewidth": 1.5,
        },
        whiskerprops={"color": "#2c3e50", "linewidth": 1.2},
        capprops={"color": "#2c3e50", "linewidth": 1.2},
    )

    # Set explicit tick positions and site labels for robust cross-version compatibility
    ax.set_xticks(range(1, len(selected_site_ids) + 1))
    ax.set_xticklabels([f"Site {s}" for s in selected_site_ids], rotation=45, ha="right", fontsize=9)

    ax.set_title(
        f"Soil Moisture Distribution across Representative In-situ Sites (SMAPVEX16-Manitoba, n={len(selected_site_ids)})",
        fontsize=13,
        fontweight="bold",
        pad=15,
    )
    ax.set_xlabel("Representative Field Sites (Sorted by Median)", fontsize=11)
    ax.set_ylabel(r"Volumetric Soil Moisture ($\mathrm{m}^3/\mathrm{m}^3$)", fontsize=11)
    ax.grid(axis="y", linestyle="--", alpha=0.5)

    plt.tight_layout()

    # Save output image
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUTPUT_PATH, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"--- [3/3] Figure successfully saved to:\n--> {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
