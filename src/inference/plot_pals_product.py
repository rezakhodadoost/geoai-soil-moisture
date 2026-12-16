import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def generate_spatial_maps():
    print("--- [1/4] جستجو و خواندن فایل محصول PALS ---")
    
    # جستجوی خودکار فایل خام یا پردازش‌شده PALS در پوشه‌های پروژه
    possible_paths = [
        "data/raw/iowa/soil_moisture/SV16I_PLTBSM_PALS_VSM_SFhi_M500_v033_v064_20160814_both.txt",
        "SV16I_PLTBSM_PALS_VSM_SFhi_M500_v033_v064_20160814_both.txt",
        "data/processed/iowa_pals_cleaned.csv"
    ]
    
    pals_path = None
    for p in possible_paths:
        if os.path.exists(p):
            pals_path = p
            break
            
    if pals_path is None:
        # جستجو با الگو در کل پروژه
        matches = glob.glob("**/SV16I_PLTBSM*.txt", recursive=True)
        if matches:
            pals_path = matches[0]

    if not pals_path or not os.path.exists(pals_path):
        print("[!] خطا: فایل محصول PALS یافت نشد. لطفاً مسیر فایل را بررسی کنید.")
        return

    print(f"[✔] منبع داده پیدا شد: {pals_path}")
    
    # خواندن داده بر اساس پسوند (txt یا csv)
    if pals_path.endswith('.txt'):
        df = pd.read_csv(pals_path, sep=r'\s+', engine='python')
    else:
        df = pd.read_csv(pals_path)

    print("--- [2/4] استخراج و تنظیم ابعاد شبکه پیکسلی (72x72) ---")
    grid_size = 72
    vsm = df['VSM'].values
    # اگر ستون خطای سنسور وجود داشت از آن وگرنه تخمین پیش‌فرض استفاده می‌شود
    vsm_err = df['VSM err'].values if 'VSM err' in df.columns else np.full_like(vsm, 0.035)

    vsm_grid = vsm.reshape((grid_size, grid_size))
    err_grid = vsm_err.reshape((grid_size, grid_size))

    # محاسبه حدود بازه و عرض عدم‌قطعیت (Conformal Prediction Width)
    mpiw_grid = 2 * 1.645 * err_grid
    upper_bound = vsm_grid + (1.645 * err_grid)
    saturation_threshold = 0.38
    saturated_risk_mask = (upper_bound >= saturation_threshold).astype(float)
    saturated_risk_mask[np.isnan(vsm_grid)] = np.nan

    print("--- [3/4] ترسیم ۴ پنل علمی (Publication-Ready) ---")
    fig, axes = plt.subplots(2, 2, figsize=(15, 13), dpi=300)
    plt.subplots_adjust(wspace=0.25, hspace=0.3)

    # پنل A: نقشه رطوبت خاک
    ax1 = axes[0, 0]
    im1 = ax1.imshow(vsm_grid, cmap='YlGnBu', vmin=0.15, vmax=0.45)
    ax1.set_title('(A) Spatial Soil Moisture (Median VSM)', fontsize=13, fontweight='bold', pad=10)
    ax1.set_xlabel('Grid Column (X)', fontsize=11)
    ax1.set_ylabel('Grid Row (Y)', fontsize=11)
    cbar1 = plt.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)
    cbar1.set_label('Volumetric Soil Moisture ($m^3/m^3$)', fontsize=10)

    # پنل B: نقشه عرض عدم‌قطعیت (MPIW)
    ax2 = axes[0, 1]
    im2 = ax2.imshow(mpiw_grid, cmap='plasma', vmin=0.02, vmax=0.20)
    ax2.set_title('(B) Uncertainty Interval Width (MPIW)', fontsize=13, fontweight='bold', pad=10)
    ax2.set_xlabel('Grid Column (X)', fontsize=11)
    ax2.set_ylabel('Grid Row (Y)', fontsize=11)
    cbar2 = plt.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)
    cbar2.set_label('90% Prediction Width ($m^3/m^3$)', fontsize=10)

    # پنل C: نقشه ریسک رژیم اشباع
    ax3 = axes[1, 0]
    im3 = ax3.imshow(saturated_risk_mask, cmap='YlOrRd', vmin=0, vmax=1)
    ax3.set_title(f'(C) Saturated Regime Risk Flag ($q_{{95}} \geq {saturation_threshold}$)', fontsize=13, fontweight='bold', pad=10)
    ax3.set_xlabel('Grid Column (X)', fontsize=11)
    ax3.set_ylabel('Grid Row (Y)', fontsize=11)
    cbar3 = plt.colorbar(im3, ax=ax3, fraction=0.046, pad=0.04, ticks=[0, 1])
    cbar3.ax.set_yticklabels(['Normal', 'Saturated Risk'])

    # پنل D: نمودار پراکنش عدم‌قطعیت در برابر رطوبت
    ax4 = axes[1, 1]
    valid_idx = ~np.isnan(vsm) & ~np.isnan(vsm_err)
    scatter = ax4.scatter(vsm[valid_idx], mpiw_grid.flatten()[valid_idx], c=vsm[valid_idx], 
                          cmap='YlGnBu', alpha=0.4, s=15, edgecolors='none')
    ax4.axvline(x=saturation_threshold, color='crimson', linestyle='--', linewidth=2, 
                label=f'Saturation Threshold ({saturation_threshold})')
    ax4.set_title('(D) Uncertainty vs. Moisture Level', fontsize=13, fontweight='bold', pad=10)
    ax4.set_xlabel('Estimated Moisture ($m^3/m^3$)', fontsize=11)
    ax4.set_ylabel('Uncertainty Width MPIW ($m^3/m^3$)', fontsize=11)
    ax4.grid(True, linestyle=':', alpha=0.6)
    ax4.legend(loc='upper right', frameon=True)

    print("--- [4/4] ذخیره تصویر نهایی ---")
    out_dir = "reports/products"
    os.makedirs(out_dir, exist_ok=True)
    out_file = os.path.join(out_dir, "spatial_product_calibrated_map.png")
    
    plt.savefig(out_file, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"\n[✔] گراف با کیفیت بالا با موفقیت در مسیر زیر ساخته شد:\n--> {out_file}")

if __name__ == "__main__":
    generate_spatial_maps()
