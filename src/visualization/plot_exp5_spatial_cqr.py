"""
src/visualization/plot_exp5_spatial_cqr.py
Publication-ready visualization for Experiment 5: Standard CQR vs Spatial-Weighted CQR.
"""

import os
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

def main():
    csv_path = "reports/exp5_spatial_cqr_transfer_metrics.csv"
    if not os.path.exists(csv_path):
        print(f"Error: {csv_path} not found!")
        return

    df = pd.read_csv(csv_path)
    df["picp_pct"] = df["picp_coverage"] * 100.0

    sns.set_theme(style="whitegrid", font_scale=1.1)
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    palette = {"Standard_CQR": "#1f77b4", "Spatial_Weighted_CQR": "#2ca02c"}
    markers = {"Standard_CQR": "o", "Spatial_Weighted_CQR": "s"}

    # Directions formatted
    dir_labels = {
        "Iowa_to_Manitoba": "Iowa -> Manitoba",
        "Manitoba_to_Iowa": "Manitoba -> Iowa"
    }

    # Plot (a): PICP Coverage
    ax0 = axes[0]
    for method in ["Standard_CQR", "Spatial_Weighted_CQR"]:
        for direction in ["Iowa_to_Manitoba", "Manitoba_to_Iowa"]:
            sub = df[(df["method"] == method) & (df["direction"] == direction)]
            ls = "-" if direction == "Iowa_to_Manitoba" else "--"
            label = f"{dir_labels[direction]} ({method.replace('_', ' ')})"
            ax0.plot(sub["k_samples"], sub["picp_pct"], marker=markers[method],
                     linestyle=ls, linewidth=2.0, color=palette[method], label=label)

    ax0.axhline(90.0, color="#d62728", linestyle=":", linewidth=2, label="Nominal Target (90%)")
    ax0.set_title("(a) Empirical Coverage (PICP)", fontweight="bold")
    ax0.set_xlabel("Calibration Sample Budget ($k$)")
    ax0.set_ylabel("Coverage (%)")
    ax0.set_ylim(80, 100)
    ax0.legend(frameon=True, fontsize=9, loc="lower right")

    # Plot (b): MPIW Width
    ax1 = axes[1]
    for method in ["Standard_CQR", "Spatial_Weighted_CQR"]:
        for direction in ["Iowa_to_Manitoba", "Manitoba_to_Iowa"]:
            sub = df[(df["method"] == method) & (df["direction"] == direction)]
            ls = "-" if direction == "Iowa_to_Manitoba" else "--"
            label = f"{dir_labels[direction]} ({method.replace('_', ' ')})"
            ax1.plot(sub["k_samples"], sub["mpiw_width"], marker=markers[method],
                     linestyle=ls, linewidth=2.0, color=palette[method], label=label)

    ax1.set_title("(b) Interval Efficiency (MPIW)", fontweight="bold")
    ax1.set_xlabel("Calibration Sample Budget ($k$)")
    ax1.set_ylabel("Mean Prediction Interval Width ($m^3/m^3$)")
    ax1.legend(frameon=True, fontsize=9, loc="upper right")

    plt.tight_layout()
    out_dir = "reports/figures"
    os.makedirs(out_dir, exist_ok=True)
    out_png = os.path.join(out_dir, "fig4_spatial_cqr_comparison.png")
    plt.savefig(out_png, dpi=300)
    plt.close()
    print(f"[SUCCESS] Figure 4 saved to: {out_png}")

if __name__ == "__main__":
    main()
