import os
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pandas as pd
import numpy as np


def plot_domain_transfer_timeline():
    print("--- [1/3] Preparing Campaign and Transfer Timeline Data ---")

    # Publication-style visual settings
    plt.rcParams["font.sans-serif"] = "DejaVu Sans"
    plt.rcParams["axes.edgecolor"] = "#333333"
    plt.rcParams["axes.linewidth"] = 0.8

    fig, ax = plt.subplots(figsize=(14, 7), dpi=300)

    # Timeline data based on the extracted records
    # Iowa: 2016-05-01 to 2016-09-30 (55,045 records)
    # Manitoba: 2016-06-08 to 2016-07-22 (9,899 records)
    tasks = [
        {
            "name": "SMAPVEX16-Iowa Campaign (Source Domain)",
            "start": "2016-05-01",
            "end": "2016-09-30",
            "color": "#1f77b4",
            "y": 3,
            "desc": "55,045 samples | Agricultural Corn/Soybean",
        },
        {
            "name": "Source Model Pre-training & Spatial CQR",
            "start": "2016-05-01",
            "end": "2016-08-31",
            "color": "#2ca02c",
            "y": 2.2,
            "desc": "Cross-Validation & Conformalized Quantile Base Fit",
        },
        {
            "name": "SMAPVEX16-Manitoba Campaign (Target Domain)",
            "start": "2016-06-08",
            "end": "2016-07-22",
            "color": "#ff7f0e",
            "y": 1.2,
            "desc": "9,899 samples | Northern Mixed Cropland",
        },
        {
            "name": "Cross-Regional Few-Shot Adaptation (k=100)",
            "start": "2016-06-08",
            "end": "2016-06-25",
            "color": "#d62728",
            "y": 0.4,
            "desc": "Target Calibration Window (Sweet-Spot Budget)",
        },
        {
            "name": "Target Transfer Evaluation Window",
            "start": "2016-06-26",
            "end": "2016-07-22",
            "color": "#9467bd",
            "y": -0.4,
            "desc": "Out-of-Distribution Assessment (Metrics & Extremes)",
        },
    ]

    print("--- [2/3] Drawing Gantt Bars and Transfer Markers ---")
    bar_height = 0.45

    for task in tasks:
        start_date = pd.to_datetime(task["start"])
        end_date = pd.to_datetime(task["end"])
        duration = (end_date - start_date).days

        # Draw the main timeline bar
        ax.barh(
            task["y"],
            duration,
            left=start_date,
            height=bar_height,
            color=task["color"],
            alpha=0.88,
            edgecolor="black",
            linewidth=1,
        )

        # Add the description inside or beside the bar
        text_pos = start_date + pd.Timedelta(days=duration / 2)
        ax.text(
            text_pos,
            task["y"],
            task["desc"],
            va="center",
            ha="center",
            color="white",
            fontweight="bold",
            fontsize=9.5,
            bbox=dict(
                boxstyle="square,pad=0.15",
                fc=task["color"],
                ec="none",
                alpha=0.3,
            ),
        )

    # Knowledge-transfer arrow from the source model to target calibration
    t_source = pd.to_datetime("2016-07-01")
    t_target = pd.to_datetime("2016-06-15")
    ax.annotate(
        "Bidirectional Knowledge Transfer & Few-Shot CQR",
        xy=(t_target, 0.65),
        xytext=(t_source, 1.8),
        arrowprops=dict(
            facecolor="#8c564b",
            edgecolor="#333333",
            arrowstyle="->",
            lw=2,
            linestyle="--",
        ),
        fontsize=10.5,
        fontweight="bold",
        color="#8c564b",
        bbox=dict(
            boxstyle="round,pad=0.4",
            fc="#fff2e6",
            ec="#8c564b",
            lw=1,
        ),
    )

    # PALS image acquisition date (2016-08-14)
    pals_date = pd.to_datetime("2016-08-14")
    ax.axvline(pals_date, color="#d62728", linestyle=":", linewidth=2, alpha=0.8)
    ax.text(
        pals_date + pd.Timedelta(days=1.5),
        2.8,
        "PALS High-Res Product\n(2016-08-14 Grid)",
        color="#d62728",
        fontsize=9.5,
        fontweight="bold",
    )

    # Configure axes and date ticks
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.xaxis.set_minor_locator(mdates.DayLocator(bymonthday=[1, 15]))
    ax.set_xlim(pd.to_datetime("2016-04-20"), pd.to_datetime("2016-10-10"))

    ax.set_yticks([task["y"] for task in tasks])
    ax.set_yticklabels(
        [task["name"] for task in tasks],
        fontsize=11,
        fontweight="semibold",
    )
    ax.invert_yaxis()  # Display tasks from top to bottom

    ax.grid(True, axis="x", linestyle="--", alpha=0.6)
    ax.set_title(
        "Temporal Timeline of SMAPVEX16 Campaigns & Cross-Regional Model Adaptation",
        fontsize=14,
        fontweight="bold",
        pad=18,
    )
    ax.set_xlabel("Timeline (Year 2016)", fontsize=11, labelpad=10)

    print("--- [3/3] Saving the Timeline Figure to the Reports Directory ---")
    out_dir = "reports"
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "domain_transfer_timeline.png")

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"\n[OK] Transfer timeline figure saved successfully:\n--> {out_path}")


if __name__ == "__main__":
    plot_domain_transfer_timeline()
