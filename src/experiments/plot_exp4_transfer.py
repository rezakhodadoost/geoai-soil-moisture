"""
src/visualization/plot_exp4_transfer.py
Generates publication-quality figures for Experiment 4: Bidirectional Transfer.
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Set style
sns.set_theme(style="whitegrid", font_scale=1.1)
plt.rcParams["font.sans-serif"] = "DejaVu Sans"

csv_path = "reports/exp4_bidirectional_transfer_metrics.csv"
if not os.path.exists(csv_path):
    raise FileNotFoundError(f"File not found: {csv_path}")

df = pd.read_csv(csv_path)

fig, axes = plt.subplots(1, 2, figsize=(14, 5), dpi=300)

directions = df["direction"].unique()
colors = {"Iowa_to_Manitoba": "#1f77b4", "Manitoba_to_Iowa": "#ff7f0e"}
labels = {
    "Iowa_to_Manitoba": "Iowa -> Manitoba (Source: 55k, Target: 1.2k)",
    "Manitoba_to_Iowa": "Manitoba -> Iowa (Source: 1.2k, Target: 55k)"
}

# Subplot 1: Empirical Coverage (PICP)
ax1 = axes[0]
for d in directions:
    sub = df[df["direction"] == d]
    ax1.plot(sub["k_samples"], sub["picp_coverage"] * 100, marker="o", lw=2.2, label=labels[d], color=colors[d])

ax1.axhline(90.0, color="red", linestyle="--", lw=1.5, label="Nominal Target (90%)")
ax1.set_title("(a) Empirical Coverage (PICP)", fontsize=13, fontweight="bold")
ax1.set_xlabel("Few-Shot Calibration Size ($k$)")
ax1.set_ylabel("Coverage (%)")
ax1.set_ylim(55, 100)
ax1.legend(loc="lower right")

# Subplot 2: Interval Width (Sharpness / MPIW)
ax2 = axes[1]
for d in directions:
    sub = df[df["direction"] == d]
    ax2.plot(sub["k_samples"], sub["mpiw_width"], marker="s", lw=2.2, label=labels[d], color=colors[d])

ax2.set_title("(b) Prediction Interval Width (MPIW)", fontsize=13, fontweight="bold")
ax2.set_xlabel("Few-Shot Calibration Size ($k$)")
ax2.set_ylabel("Mean Prediction Interval Width ($m^3/m^3$)")
ax2.legend(loc="upper right")

plt.tight_layout()
out_fig = "reports/figures/fig3_bidirectional_transfer.png"
os.makedirs("reports/figures", exist_ok=True)
plt.savefig(out_fig, bbox_inches="tight")
print(f"[SUCCESS] Bidirectional transfer figure saved to: {out_fig}")
