"""
Generate publication-quality figures for the Uncertainty-Aware GeoAI paper.
Outputs 300-DPI publication figures to reports/figures/
"""

import os
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Matplotlib styling for high-tier academic journals
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.titlesize": 14,
    "lines.linewidth": 1.5,
    "lines.markersize": 6,
    "figure.dpi": 300,
})


def plot_exp2_benchmark(reports_dir: Path, figures_dir: Path):
    """Plot Model Comparison Benchmark across spatial blocks."""
    summary_path = reports_dir / "exp2_summary_metrics.csv"
    if not summary_path.is_file():
        print(f"Skipping Exp2 plot: {summary_path} not found.")
        return

    df = pd.read_csv(summary_path)

    fig, ax1 = plt.subplots(figsize=(8, 4.5))

    models = df["model"].tolist()
    # Clean model labels
    clean_labels = [m.replace("_", " ").title() for m in models]
    x = np.arange(len(models))
    width = 0.35

    color_rmse = "#2b5c8f"
    color_r2 = "#d95f02"

    bars1 = ax1.bar(x - width / 2, df["rmse"], width, label="RMSE (m³/m³)", color=color_rmse, alpha=0.85)
    ax1.set_ylabel("RMSE (m³/m³)", color=color_rmse, fontweight="bold")
    ax1.set_ylim(0, max(df["rmse"]) * 1.3)
    ax1.tick_params(axis="y", labelcolor=color_rmse)
    ax1.set_xticks(x)
    ax1.set_xticklabels(clean_labels, rotation=15, ha="right")

    ax2 = ax1.twinx()
    bars2 = ax2.bar(x + width / 2, df["r2"], width, label="R² Score", color=color_r2, alpha=0.85)
    ax2.set_ylabel("R² Score", color=color_r2, fontweight="bold")
    ax2.set_ylim(0, 1.0)
    ax2.tick_params(axis="y", labelcolor=color_r2)

    # Annotate values on top of bars
    for bar in bars1:
        yval = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2.0, yval + 0.0008, f"{yval:.4f}", ha="center", va="bottom", fontsize=8)

    for bar in bars2:
        yval = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2.0, yval + 0.02, f"{yval:.3f}", ha="center", va="bottom", fontsize=8)

    plt.title("Spatial Block Cross-Validation Benchmark (SMAPVEX16-Iowa)", pad=15)
    fig.tight_layout()

    out_file = figures_dir / "fig1_model_benchmark.png"
    plt.savefig(out_file, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_file}")


def plot_exp3_spatial_cqr(figures_dir: Path):
    """Plot Standard vs Distance-Weighted CQR across spatial folds."""
    folds = [1, 2, 3, 4, 5]
    std_cov = [92.80, 86.09, 92.07, 82.54, 78.87]
    weighted_cov = [93.20, 86.62, 92.58, 82.75, 79.38]

    std_w = [0.0776, 0.0678, 0.0808, 0.0743, 0.0723]
    weighted_w = [0.0785, 0.0683, 0.0817, 0.0746, 0.0728]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

    x = np.arange(len(folds))
    width = 0.35

    # 1. Coverage Comparison
    ax1.bar(x - width / 2, std_cov, width, label="Standard CQR", color="#4575b4", alpha=0.85)
    ax1.bar(x + width / 2, weighted_cov, width, label="Distance-Weighted CQR", color="#d73027", alpha=0.85)
    ax1.axhline(90.0, color="black", linestyle="--", linewidth=1.2, label="Nominal Target (90%)")
    ax1.set_xlabel("Spatial Block Fold")
    ax1.set_ylabel("Empirical Coverage (%)")
    ax1.set_title("(a) Empirical Coverage per Spatial Fold")
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"Fold {f}" for f in folds])
    ax1.set_ylim(70, 100)
    ax1.legend(loc="lower right")
    ax1.grid(axis="y", linestyle=":", alpha=0.6)

    # 2. Width Comparison
    ax2.bar(x - width / 2, std_w, width, label="Standard CQR", color="#4575b4", alpha=0.85)
    ax2.bar(x + width / 2, weighted_w, width, label="Distance-Weighted CQR", color="#d73027", alpha=0.85)
    ax2.set_xlabel("Spatial Block Fold")
    ax2.set_ylabel("Prediction Interval Width (m³/m³)")
    ax2.set_title("(b) Interval Sharpness / Efficiency")
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"Fold {f}" for f in folds])
    ax2.set_ylim(0.05, 0.10)
    ax2.legend(loc="lower right")
    ax2.grid(axis="y", linestyle=":", alpha=0.6)

    fig.suptitle("Spatial Covariate Shift Mitigation: Standard vs Distance-Weighted CQR", y=1.02)
    fig.tight_layout()

    out_file = figures_dir / "fig2_spatial_cqr_improvement.png"
    plt.savefig(out_file, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_file}")


def plot_exp4_transfer(reports_dir: Path, figures_dir: Path):
    """Plot Cross-Regional Transfer & Few-Shot Conformal Adaptation."""
    transfer_path = reports_dir / "exp4_transfer_results.csv"
    if not transfer_path.is_file():
        print(f"Skipping Exp4 plot: {transfer_path} not found.")
        return

    df = pd.read_csv(transfer_path)

    # Zero-shot baseline point
    zero_shot_k = 0
    zero_shot_cov = 72.38
    zero_shot_w = 0.2315

    k_vals = [zero_shot_k] + df["k_samples"].tolist()
    coverages = [zero_shot_cov] + (df["coverage"] * 100.0).tolist()
    widths = [zero_shot_w] + df["width"].tolist()

    fig, ax1 = plt.subplots(figsize=(8, 4.5))

    color_cov = "#1b7837"
    color_width = "#762a83"

    # Coverage Curve
    line1 = ax1.plot(k_vals, coverages, marker="o", color=color_cov, linewidth=2, label="Empirical Coverage (%)")
    ax1.axhline(90.0, color="gray", linestyle="--", linewidth=1.2, label="Nominal Target (90%)")
    ax1.set_xlabel("Target Calibration Sample Size ($k$)")
    ax1.set_ylabel("Empirical Coverage (%)", color=color_cov, fontweight="bold")
    ax1.tick_params(axis="y", labelcolor=color_cov)
    ax1.set_ylim(65, 100)
    ax1.set_xticks(k_vals)
    ax1.set_xticklabels(["0\n(Zero-Shot)", "50", "100", "250", "500"])
    ax1.grid(True, linestyle=":", alpha=0.5)

    # Width on secondary axis
    ax2 = ax1.twinx()
    line2 = ax2.plot(k_vals, widths, marker="s", color=color_width, linewidth=2, linestyle="-.", label="Interval Width (m³/m³)")
    ax2.set_ylabel("Prediction Interval Width (m³/m³)", color=color_width, fontweight="bold")
    ax2.tick_params(axis="y", labelcolor=color_width)
    ax2.set_ylim(0.15, 0.40)

    # Combined legend
    lines = line1 + [plt.Line2D([0], [0], color="gray", linestyle="--")] + line2
    labels = ["Empirical Coverage", "Target Coverage (90%)", "Interval Width"]
    ax1.legend(lines, labels, loc="center right")

    plt.title("Cross-Regional Conformal Adaptation (Iowa -> Manitoba)", pad=15)
    fig.tight_layout()

    out_file = figures_dir / "fig3_cross_regional_adaptation.png"
    plt.savefig(out_file, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_file}")


def main():
    base_dir = Path(".")
    reports_dir = base_dir / "reports"
    figures_dir = reports_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    print("Generating Publication-Ready Figures...")
    plot_exp2_benchmark(reports_dir, figures_dir)
    plot_exp3_spatial_cqr(figures_dir)
    plot_exp4_transfer(reports_dir, figures_dir)
    print("All figures successfully exported to reports/figures/")


if __name__ == "__main__":
    main()
import pandas as pd
import numpy as np
import io

data = """k_samples,coverage,width,q_hat
50,0.8981337480559876,0.328317032287347,0.048412314642048
100,0.8972491909385113,0.32803437749421144,0.04828892597423266
250,0.916206261510129,0.3408253076893315,0.054811033759553984
500,0.8839712918660287,0.3187663181939347,0.04394046197303832"""

df = pd.read_csv(io.StringIO(data))

mean_cov = df['coverage'].mean()
mean_width = df['width'].mean()
mean_q_hat = df['q_hat'].mean()
cov_diff = mean_cov - 0.90
abs_cov_diff = abs(mean_cov - 0.90)

print(f"Rows count: {len(df)}")
print(f"Mean Coverage: {mean_cov:.8f} ({mean_cov*100:.4f}%)")
print(f"Mean Width: {mean_width:.8f}")
print(f"Mean q_hat: {mean_q_hat:.8f}")
print(f"Difference from 0.90 target (mean_cov - 0.90): {cov_diff:.8f} ({cov_diff*100:.4f} percentage points)")
print(f"Absolute difference from 0.90 target: {abs_cov_diff:.8f}")

for idx, row in df.iterrows():
    diff = row['coverage'] - 0.90
    print(f"k={int(row['k_samples'])}: coverage={row['coverage']:.6f}, diff_from_0.90={diff:+.6f}, width={row['width']:.6f}, q_hat={row['q_hat']:.6f}")