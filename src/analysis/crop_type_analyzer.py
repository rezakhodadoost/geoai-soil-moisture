import os
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

def run_soil_moisture_station_analysis():
    print("--- [1/3] بارگذاری داده‌های ایستگاه‌های آیووا (SMAPVEX16-Iowa) ---")
    
    project_root = Path(__file__).resolve().parents[2]
    file_path = project_root / "data" / "raw" / "iowa" / "soil_moisture" / "SMAPVEX16_IA_PermNet_v0.csv"
    
    if not file_path.exists():
        file_path = Path("data/raw/iowa/soil_moisture/SMAPVEX16_IA_PermNet_v0.csv")
        
    if not file_path.exists():
        print(f"[!] خطا: فایل در مسیر زیر یافت نشد:\n{file_path}")
        return

    print(f"[✔] فایل پیدا شد: {file_path}")

    # خواندن فایل با هدر دو سطحی
    raw_df = pd.read_csv(file_path, header=[0, 1], skipinitialspace=True)
    
    # استخراج ستون‌های رطوبت خاک (SM5)
    sm_cols = []
    station_names = []
    for col in raw_df.columns:
        var_name = str(col[0]).strip()
        station_id = str(col[1]).strip()
        if "SM5" in var_name and not "ST" in var_name and not "P_" in var_name:
            if station_id and station_id != "nan" and not station_id.startswith("Unnamed"):
                sm_cols.append(col)
                station_names.append(f"Station {station_id}")
    
    if len(sm_cols) == 0:
        sm_idx = [5 + 4 * i for i in range(15) if (5 + 4 * i) < raw_df.shape[1]]
        sm_data = raw_df.iloc[:, sm_idx].copy()
        sm_data.columns = [f"Station {i+1}" for i in range(len(sm_idx))]
    else:
        sm_data = raw_df[sm_cols].copy()
        sm_data.columns = station_names

    sm_data = sm_data.apply(pd.to_numeric, errors='coerce')
    sm_data = sm_data[(sm_data >= 0.0) & (sm_data <= 0.8)]

    print(f"[✔] تعداد رکوردهای ساعتی بارگذاری‌شده: {len(sm_data)}")

    print("\n--- [2/3] محاسبه شاخص‌های توزیع رطوبت خاک ایستگاه‌ها ---")
    summary = pd.DataFrame({
        "Mean (m3/m3)": sm_data.mean(),
        "Median (m3/m3)": sm_data.median(),
        "Std (m3/m3)": sm_data.std(),
        "Q25 (Deficit)": sm_data.quantile(0.25),
        "Q75 (Saturated)": sm_data.quantile(0.75)
    })
    print(summary.to_string())

    print("\n--- [3/3] رسم و ذخیره نمودار مقایسه‌ای ایستگاه‌ها ---")
    reports_dir = project_root / "reports" / "products"
    reports_dir.mkdir(parents=True, exist_ok=True)
    out_fig = reports_dir / "station_moisture_distribution.png"

    plt.figure(figsize=(13, 6), dpi=300)
    
    # رسم باکس‌پلات بدون آرگومان labels برای سازگاری کامل با نسخه‌های مختلف matplotlib
    data_to_plot = [sm_data[col].dropna() for col in sm_data.columns]
    box = plt.boxplot(
        data_to_plot,
        patch_artist=True,
        showfliers=False,
        medianprops=dict(color='#d62728', linewidth=2),
        whiskerprops=dict(color='#333333', linewidth=1.2),
        capprops=dict(color='#333333', linewidth=1.2)
    )

    plt.xticks(range(1, len(sm_data.columns) + 1), sm_data.columns, rotation=45, ha='right', fontsize=9)

    for patch in box['boxes']:
        patch.set_facecolor('#dcebf7')
        patch.set_edgecolor('#1f77b4')
        patch.set_linewidth(1.4)

    plt.title("Spatial Soil Moisture Distribution across In-situ Stations (SMAPVEX16-Iowa)", fontsize=13, fontweight='bold', pad=12)
    plt.xlabel("Permanent Soil Moisture Network Stations (Field Plots)", fontsize=11)
    plt.ylabel("Volumetric Soil Moisture ($m^3/m^3$)", fontsize=11)
    plt.grid(axis='y', linestyle='--', alpha=0.5)

    plt.tight_layout()
    plt.savefig(out_fig)
    plt.close()

    print(f"\n[✔] نمودار با موفقیت ذخیره شد:\n--> {out_fig}")

if __name__ == "__main__":
    run_soil_moisture_station_analysis()
