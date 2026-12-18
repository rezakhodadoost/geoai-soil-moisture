import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def generate_spatial_maps():
    print("--- [1/4] Locating and Reading PALS Product File ---")
    
    # Candidate file paths for raw and preprocessed PALS dataset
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
        # Recursive glob search across workspace if standard paths do not match
        matches = glob.glob("**/SV16I_PLTBSM*.txt", recursive=True)
        if matches:
            pals_path = matches[0]

    if not pals_path or not os.path.exists(pals_path):
        print("[!] Error: PALS product file could not be found. Please verify the target directory.")
        return

    print(f"[OK] Data source resolved: {pals_path}")
    
    # Read tabular data based on file extension
    if pals_path.endswith('.txt'):
        df = pd.read_csv(pals_path, sep=r'\s+', engine='python')
    else:
        df = pd.read_csv(pals_path)

    print("--- [2/4] Extracting and Reshaping Spatial Grid (72x72) ---")
    grid_size = 72
    expected_cells = grid_size * grid_size
    
    vsm = df['VSM'].values
    # Utilize reported sensor error if available; otherwise initialize default uncertainty baseline
    vsm_err = df['VSM err'].values if 'VSM err' in df.columns else np.full_like(vsm, 0.035)

    if len(vsm) < expected_cells:
        print(f"[!] Error: Record count ({len(vsm)}) is smaller than required 72x72 grid ({expected_cells}).")
        return

    # Truncate or select exact grid dimensions
    vsm_grid = vsm[:expected_cells].reshape((grid_size, grid_size))
    err_grid = vsm_err[:expected_cells].reshape((grid_size, grid_size))

    # Calculate 90% prediction interval width (MPIW) and upper quantile bound
    mpiw_grid = 2 * 1.645 * err_grid
    upper_bound = vsm_grid + (1.645 * err_grid)
    saturation_threshold = 0.38
    saturated_risk_mask = (upper_bound >= saturation_threshold).astype(float)
    saturated_risk_mask[np.isnan(vsm_grid)] = np.nan

    print("--- [3/4] Rendering 4-Panel Diagnostic Publication Figure ---")
    fig, axes = plt.subplots(2, 2, figsize=(15, 13), dpi=300)
    plt.subplots_adjust(wspace=0.25, hspace=0.3)

    # Panel A: Spatial soil moisture distribution
    ax1 = axes[0, 0]
    im1 = ax1.imshow(vsm_grid, cmap='YlGnBu', vmin=0.15, vmax=0.45)
    ax1.set_title('(A) Spatial Soil Moisture (Median VSM)', fontsize=13, fontweight='bold', pad=10)
    ax1.set_xlabel('Grid Column (X)', fontsize=11)
    ax1.set_ylabel('Grid Row (Y)', fontsize=11)
    cbar1 = plt.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)
    cbar1.set_label(r'Volumetric Soil Moisture ($\mathrm{m}^3/\mathrm{m}^3$)', fontsize=10)

    # Panel B: Uncertainty interval width (MPIW)
    ax2 = axes[0, 1]
    im2 = ax2.imshow(mpiw_grid, cmap='plasma', vmin=0.02, vmax=0.20)
    ax2.set_title('(B) Uncertainty Interval Width (MPIW)', fontsize=13, fontweight='bold', pad=10)
    ax2.set_xlabel('Grid Column (X)', fontsize=11)
    ax2.set_ylabel('Grid Row (Y)', fontsize=11)
    cbar2 = plt.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)
    cbar2.set_label(r'90% Prediction Width ($\mathrm{m}^3/\mathrm{m}^3$)', fontsize=10)

    # Panel C: Saturated regime risk flag
    ax3 = axes[1, 0]
    im3 = ax3.imshow(saturated_risk_mask, cmap='YlOrRd', vmin=0, vmax=1)
    ax3.set_title(f'(C) Saturated Regime Risk Flag ($q_{{95}} \\geq {saturation_threshold}$)', fontsize=13, fontweight='bold', pad=10)
    ax3.set_xlabel('Grid Column (X)', fontsize=11)
    ax3.set_ylabel('Grid Row (Y)', fontsize=11)
    cbar3 = plt.colorbar(im3, ax=ax3, fraction=0.046, pad=0.04, ticks=[0, 1])
    cbar3.ax.set_yticklabels(['Normal', 'Saturated Risk'])

    # Panel D: Uncertainty width vs. estimated moisture level
    ax4 = axes[1, 1]
    vsm_flat = vsm[:expected_cells]
    err_flat = vsm_err[:expected_cells]
    valid_idx = ~np.isnan(vsm_flat) & ~np.isnan(err_flat)
    
    scatter = ax4.scatter(
        vsm_flat[valid_idx], 
        mpiw_grid.flatten()[valid_idx], 
        c=vsm_flat[valid_idx], 
        cmap='YlGnBu', 
        alpha=0.4, 
        s=15, 
        edgecolors='none'
    )
    ax4.axvline(
        x=saturation_threshold, 
        color='crimson', 
        linestyle='--', 
        linewidth=2, 
        label=f'Saturation Threshold ({saturation_threshold})'
    )
    ax4.set_title('(D) Uncertainty vs. Moisture Level', fontsize=13, fontweight='bold', pad=10)
    ax4.set_xlabel(r'Estimated Moisture ($\mathrm{m}^3/\mathrm{m}^3$)', fontsize=11)
    ax4.set_ylabel(r'Uncertainty Width MPIW ($\mathrm{m}^3/\mathrm{m}^3$)', fontsize=11)
    ax4.grid(True, linestyle=':', alpha=0.6)
    ax4.legend(loc='upper right', frameon=True)

    print("--- [4/4] Saving Final Visualization Output ---")
    out_dir = "reports/products"
    os.makedirs(out_dir, exist_ok=True)
    out_file = os.path.join(out_dir, "spatial_product_calibrated_map.png")
    
    plt.savefig(out_file, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"\n[OK] High-resolution diagnostic map saved successfully to:\n--> {out_file}")

if __name__ == "__main__":
    generate_spatial_maps()
