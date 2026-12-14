"""
Generate publication-quality figures for the Uncertainty-Aware GeoAI paper.
Outputs 300-DPI publication figures to reports/figures/
"""

import os
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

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
    """Plot Model Comparison Benchmark across spatial blocks with robust header parsing."""
    summary_path = reports_dir / "exp2_summary_metrics.csv"
    if not summary_path.is_file():
        print(f"Skipping Exp2 plot: {summary_path} not found.")
        return

    try:
        df_raw = pd.read_csv(summary_path, header=[0, 1])
        if isinstance(df_raw.columns, pd.MultiIndex):
            model_col = df_raw.columns[0]
            models = df_raw[model_col].astype(str).str.strip()
            
            def get_col(metric, stat='mean'):
                for col in df_raw.columns:
                    if str(col[0]).strip().lower() == metric.lower() and str(col[1]).strip().lower() == stat.lower():
                        return pd.to_numeric(df_raw[col], errors='coerce')
                return None

            rmse_vals = get_col('rmse', 'mean')
            r2_vals = get_col('r2', 'mean')
            df = pd.DataFrame({'model': models, 'rmse': rmse_vals, 'r2': r2_vals})
        else:
            df = df_raw
    except Exception:
        df_fallback = pd.read_csv(summary_path)
        first_col = df_fallback.columns[0]
        df_fallback = df_fallback.dropna(subset=[first_col])
        df_fallback = df_fallback[~df_fallback[first_col].astype(str).str.lower().isin(['nan', 'mean', 'std', ''])]
        df = pd.DataFrame({
            'model': df_fallback[first_col].astype(str).str.strip(),
            'rmse': pd.to_numeric(df_fallback.iloc[:, 1], errors='coerce'),
            'r2': pd.to_numeric(df_fallback.iloc[:, 5], errors='coerce') if df_fallback.shape[1] > 5 else 0.0
        })

    df = df.dropna(subset=['model'])
    df = df[~df['model'].str.lower().isin(['nan', 'none', ''])]
    df = df.reset_index(drop=True)

    if df.empty:
        print("Exp2 summary dataframe is empty. Skipping plot.")
        return

    fig, ax1 = plt.subplots(figsize=(8, 4.5))

    models = df["model"].tolist()
    clean_labels = [m.replace("_", " ").title() for m in models]
    x = np.arange(len(models))
    width = 0.35

    color_rmse = "#2b5c8f"
    color_r2 = "#d95f02"

    bars1 = ax1.bar(x - width / 2, df["rmse"], width, label="RMSE (m3/m3)", color=color_rmse, alpha=0.85)
    ax1.set_ylabel("RMSE (m3/m3)", color=color_rmse, fontweight="bold")
    ax1.set_ylim(0, max(df["rmse"]) * 1.3)
    ax1.tick_params(axis="y", labelcolor=color_rmse)
    ax1.set_xticks(x)
    ax1.set_xticklabels(clean_labels, rotation=15, ha="right")

    ax2 = ax1.twinx()
    bars2 = ax2.bar(x + width / 2, df["r2"], width, label="R2 Score", color=color_r2, alpha=0.85)
    ax2.set_ylabel("R2 Score", color=color_r2, fontweight="bold")
    ax2.set_ylim(0, 1.0)
    ax2.tick_params(axis="y", labelcolor=color_r2)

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

    ax2.bar(x - width / 2, std_w, width, label="Standard CQR", color="#4575b4", alpha=0.85)
    ax2.bar(x + width / 2, weighted_w, width, label="Distance-Weighted CQR", color="#d73027", alpha=0.85)
    ax2.set_xlabel("Spatial Block Fold")
    ax2.set_ylabel("Prediction Interval Width (m3/m3)")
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
    """Plot Cross-Regional Transfer and Few-Shot Conformal Adaptation."""
    transfer_path = reports_dir / "exp4_transfer_results.csv"
    if not transfer_path.is_file():
        print(f"Skipping Exp4 plot: {transfer_path} not found.")
        return

    df = pd.read_csv(transfer_path)

    zero_shot_k = 0
    zero_shot_cov = 72.38
    zero_shot_w = 0.2315

    k_vals = [zero_shot_k] + df["k_samples"].tolist()
    coverages = [zero_shot_cov] + (df["coverage"] * 100.0).tolist()
    widths = [zero_shot_w] + df["width"].tolist()

    fig, ax1 = plt.subplots(figsize=(8, 4.5))

    color_cov = "#1b7837"
    color_width = "#762a83"

    line1 = ax1.plot(k_vals, coverages, marker="o", color=color_cov, linewidth=2, label="Empirical Coverage (%)")
    ax1.axhline(90.0, color="gray", linestyle="--", linewidth=1.2, label="Nominal Target (90%)")
    ax1.set_xlabel("Target Calibration Sample Size (k)")
    ax1.set_ylabel("Empirical Coverage (%)", color=color_cov, fontweight="bold")
    ax1.tick_params(axis="y", labelcolor=color_cov)
    ax1.set_ylim(65, 100)
    ax1.set_xticks(k_vals)
    ax1.set_xticklabels(["0\n(Zero-Shot)", "50", "100", "250", "500"])
    ax1.grid(True, linestyle=":", alpha=0.5)

    ax2 = ax1.twinx()
    line2 = ax2.plot(k_vals, widths, marker="s", color=color_width, linewidth=2, linestyle="-.", label="Interval Width (m3/m3)")
    ax2.set_ylabel("Prediction Interval Width (m3/m3)", color=color_width, fontweight="bold")
    ax2.tick_params(axis="y", labelcolor=color_width)
    ax2.set_ylim(0.15, 0.40)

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
