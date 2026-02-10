#!/usr/bin/env python3
"""
Enhanced ISLES-2022 vs BraTS2020 Slice Index Bias Analysis

This script performs a deeper investigation into the slice index bias problem,
comparing ISLES-2022 with BraTS2020 (where the user experienced overfitting issues).

Key Questions:
1. Is there a consistent anatomical position where lesions appear?
2. Do lesions correlate with specific absolute slice indices?
3. How does the distribution compare between datasets?
4. What is the actual risk of slide-index-based overfitting?
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import nibabel as nib
from collections import defaultdict
import random

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent
ISLES_PATH = PROJECT_ROOT / "datasets" / "ISLES-2022" / "ISLES-2022"
BRATS_CSV = PROJECT_ROOT / "datasets" / "brats2020" / "train.csv"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "isles_analysis"

def load_nifti(path):
    """Load a NIfTI file and return the data array."""
    img = nib.load(str(path))
    return img.get_fdata()

def analyze_isles_detailed():
    """Detailed analysis of ISLES-2022 with focus on bias patterns."""
    print("\n" + "="*70)
    print("ISLES-2022 DETAILED ANALYSIS")
    print("="*70)
    
    results = {
        "cases": [],
        "absolute_lesion_slices": [],  # List of all slice indices with lesions
        "normalized_positions": [],
        "lesion_start_abs": [],
        "lesion_end_abs": [],
        "total_slices": [],
        "lesion_coverage_pct": []
    }
    
    # Find all cases
    cases = []
    for subdir in sorted(ISLES_PATH.glob("sub-strokecase*")):
        if subdir.is_dir() and "derivatives" not in str(subdir):
            case_id = subdir.name
            flair_path = subdir / "ses-0001" / "anat" / f"{case_id}_ses-0001_FLAIR.nii"
            mask_path = ISLES_PATH / "derivatives" / case_id / "ses-0001" / f"{case_id}_ses-0001_msk.nii"
            
            if flair_path.exists() and mask_path.exists():
                cases.append({"id": case_id, "flair": flair_path, "mask": mask_path})
    
    print(f"Total cases found: {len(cases)}")
    
    # Analyze each case
    for i, case in enumerate(cases[:100]):  # Analyze up to 100 cases
        print(f"[{i+1}] {case['id']}", end="\r")
        
        try:
            mask = load_nifti(case["mask"])
            total_slices = mask.shape[2]
            
            # Find all slices with lesions
            lesion_slices_abs = []
            for z in range(total_slices):
                if np.sum(mask[:, :, z] > 0) > 0:
                    lesion_slices_abs.append(z)
                    results["absolute_lesion_slices"].append(z)
                    results["normalized_positions"].append(z / total_slices)
            
            if lesion_slices_abs:
                results["lesion_start_abs"].append(lesion_slices_abs[0])
                results["lesion_end_abs"].append(lesion_slices_abs[-1])
                coverage = len(lesion_slices_abs) / total_slices * 100
                results["lesion_coverage_pct"].append(coverage)
            
            results["total_slices"].append(total_slices)
            results["cases"].append({
                "id": case["id"],
                "total_slices": total_slices,
                "lesion_start": lesion_slices_abs[0] if lesion_slices_abs else None,
                "lesion_end": lesion_slices_abs[-1] if lesion_slices_abs else None,
                "lesion_slices_count": len(lesion_slices_abs)
            })
            
        except Exception as e:
            print(f"\nError {case['id']}: {e}")
    
    print(f"\nAnalyzed {len(results['cases'])} cases")
    return results

def analyze_brats_from_csv():
    """Analyze BraTS2020 slice distribution from CSV."""
    print("\n" + "="*70)
    print("BRATS2020 ANALYSIS (From CSV)")
    print("="*70)
    
    if not BRATS_CSV.exists():
        print(f"BraTS CSV not found: {BRATS_CSV}")
        return None
    
    df = pd.read_csv(BRATS_CSV)
    print(f"Total rows: {len(df)}")
    print(f"Columns: {df.columns.tolist()}")
    
    # Extract slice indices
    df["slice_idx"] = df["slice"].astype(int)
    df["has_tumor"] = df["target"].astype(bool)
    
    results = {
        "slice_indices": df["slice_idx"].tolist(),
        "has_tumor": df["has_tumor"].tolist(),
        "tumor_slice_indices": df[df["has_tumor"]]["slice_idx"].tolist(),
        "volumes": df["volume"].unique().tolist()
    }
    
    print(f"Unique volumes: {len(results['volumes'])}")
    print(f"Total slices: {len(results['slice_indices'])}")
    print(f"Tumor slices: {len(results['tumor_slice_indices'])}")
    
    return results, df

def compare_distributions(isles_results, brats_results, brats_df):
    """Compare slice distributions between datasets."""
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # ========== ISLES-2022 ==========
    
    # 1. ISLES: Absolute slice indices with lesions
    ax1 = axes[0, 0]
    ax1.hist(isles_results["absolute_lesion_slices"], bins=30, edgecolor='black', 
             alpha=0.7, color='steelblue')
    ax1.set_xlabel("Absolute Slice Index", fontsize=11)
    ax1.set_ylabel("Count", fontsize=11)
    ax1.set_title("ISLES-2022: Lesion Distribution\nby ABSOLUTE Slice Index", 
                  fontsize=12, fontweight='bold')
    ax1.axvline(x=np.median(isles_results["absolute_lesion_slices"]), 
                color='red', linestyle='--', label=f'Median: {np.median(isles_results["absolute_lesion_slices"]):.0f}')
    ax1.legend()
    
    # 2. ISLES: Normalized positions
    ax2 = axes[0, 1]
    ax2.hist(isles_results["normalized_positions"], bins=20, edgecolor='black', 
             alpha=0.7, color='steelblue')
    ax2.set_xlabel("Normalized Slice Position (0-1)", fontsize=11)
    ax2.set_ylabel("Count", fontsize=11)
    ax2.set_title("ISLES-2022: Lesion Distribution\nby NORMALIZED Position", 
                  fontsize=12, fontweight='bold')
    ax2.axvline(x=0.5, color='red', linestyle='--', label='Midpoint')
    ax2.legend()
    
    # 3. ISLES: Start slice distribution
    ax3 = axes[0, 2]
    ax3.hist(isles_results["lesion_start_abs"], bins=20, edgecolor='black', 
             alpha=0.7, color='coral', label='Start')
    ax3.hist(isles_results["lesion_end_abs"], bins=20, edgecolor='black', 
             alpha=0.5, color='green', label='End')
    ax3.set_xlabel("Absolute Slice Index", fontsize=11)
    ax3.set_ylabel("Count", fontsize=11)
    ax3.set_title("ISLES-2022: Lesion Start/End\nSlice Distribution", 
                  fontsize=12, fontweight='bold')
    ax3.legend()
    
    # ========== BRATS2020 ==========
    
    if brats_results:
        # 4. BraTS: Absolute slice indices with tumors
        ax4 = axes[1, 0]
        ax4.hist(brats_results["tumor_slice_indices"], bins=30, edgecolor='black', 
                 alpha=0.7, color='orange')
        ax4.set_xlabel("Absolute Slice Index", fontsize=11)
        ax4.set_ylabel("Count", fontsize=11)
        ax4.set_title("BraTS2020: Tumor Distribution\nby ABSOLUTE Slice Index", 
                      fontsize=12, fontweight='bold')
        median = np.median(brats_results["tumor_slice_indices"])
        ax4.axvline(x=median, color='red', linestyle='--', label=f'Median: {median:.0f}')
        ax4.legend()
        
        # 5. BraTS: All slices distribution
        ax5 = axes[1, 1]
        ax5.hist(brats_results["slice_indices"], bins=30, edgecolor='black', 
                 alpha=0.7, color='gray', label='All slices')
        ax5.hist(brats_results["tumor_slice_indices"], bins=30, edgecolor='black', 
                 alpha=0.7, color='red', label='Tumor slices')
        ax5.set_xlabel("Absolute Slice Index", fontsize=11)
        ax5.set_ylabel("Count", fontsize=11)
        ax5.set_title("BraTS2020: All vs Tumor Slices\nDistribution Comparison", 
                      fontsize=12, fontweight='bold')
        ax5.legend()
        
        # 6. Side-by-side comparison of normalized positions
        ax6 = axes[1, 2]
        
        # Normalize BraTS slices (assuming 155 slices per volume for BraTS2020)
        brats_normalized = [s / 155 for s in brats_results["tumor_slice_indices"]]
        
        # Plot both
        ax6.hist(isles_results["normalized_positions"], bins=20, edgecolor='black', 
                 alpha=0.6, color='steelblue', label='ISLES-2022', density=True)
        ax6.hist(brats_normalized, bins=20, edgecolor='black', 
                 alpha=0.6, color='orange', label='BraTS2020', density=True)
        ax6.set_xlabel("Normalized Slice Position (0-1)", fontsize=11)
        ax6.set_ylabel("Density", fontsize=11)
        ax6.set_title("ISLES vs BraTS:\nNormalized Position Comparison", 
                      fontsize=12, fontweight='bold')
        ax6.legend()
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "isles_vs_brats_comparison.png", dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"\n✅ Saved comparison plot: {OUTPUT_DIR / 'isles_vs_brats_comparison.png'}")

def statistical_bias_test(isles_results, brats_results):
    """Perform statistical tests for slice index bias."""
    
    print("\n" + "="*70)
    print("STATISTICAL BIAS ANALYSIS")
    print("="*70)
    
    # ===== ISLES-2022 =====
    print("\n📊 ISLES-2022 Analysis:")
    print("-" * 40)
    
    abs_slices = np.array(isles_results["absolute_lesion_slices"])
    norm_pos = np.array(isles_results["normalized_positions"])
    
    print(f"Absolute slice indices:")
    print(f"  Range: {abs_slices.min()} - {abs_slices.max()}")
    print(f"  Mean: {abs_slices.mean():.1f}")
    print(f"  Std: {abs_slices.std():.1f}")
    print(f"  Median: {np.median(abs_slices):.1f}")
    
    print(f"\nNormalized positions:")
    print(f"  Mean: {norm_pos.mean():.3f}")
    print(f"  Std: {norm_pos.std():.3f}")
    print(f"  Median: {np.median(norm_pos):.3f}")
    
    # Check for uniform distribution
    from scipy import stats
    
    # Kolmogorov-Smirnov test for uniformity
    ks_stat, ks_p = stats.kstest(norm_pos, 'uniform')
    print(f"\nKS Test for Uniformity:")
    print(f"  Statistic: {ks_stat:.4f}")
    print(f"  p-value: {ks_p:.4f}")
    
    if ks_p < 0.05:
        print("  ⚠️  Distribution is NOT uniform (p < 0.05)")
        print("  There IS a bias in lesion positions!")
    else:
        print("  ✅ Distribution appears uniform (p >= 0.05)")
    
    # ===== BRATS2020 =====
    if brats_results:
        print(f"\n📊 BraTS2020 Analysis:")
        print("-" * 40)
        
        tumor_slices = np.array(brats_results["tumor_slice_indices"])
        brats_norm = tumor_slices / 155  # Assuming 155 slices per volume
        
        print(f"Absolute slice indices:")
        print(f"  Range: {tumor_slices.min()} - {tumor_slices.max()}")
        print(f"  Mean: {tumor_slices.mean():.1f}")
        print(f"  Std: {tumor_slices.std():.1f}")
        print(f"  Median: {np.median(tumor_slices):.1f}")
        
        print(f"\nNormalized positions (assuming 155 slices/vol):")
        print(f"  Mean: {brats_norm.mean():.3f}")
        print(f"  Std: {brats_norm.std():.3f}")
        
        ks_stat_b, ks_p_b = stats.kstest(brats_norm, 'uniform')
        print(f"\nKS Test for Uniformity:")
        print(f"  Statistic: {ks_stat_b:.4f}")
        print(f"  p-value: {ks_p_b:.4f}")
        
        if ks_p_b < 0.05:
            print("  ⚠️  Distribution is NOT uniform (p < 0.05)")
        else:
            print("  ✅ Distribution appears uniform")
    
    # ===== OVERFITTING RISK ASSESSMENT =====
    print("\n" + "="*70)
    print("OVERFITTING RISK ASSESSMENT")
    print("="*70)
    
    # Calculate coefficient of variation for absolute positions
    cv_isles = abs_slices.std() / abs_slices.mean() * 100
    print(f"\nISLES-2022:")
    print(f"  Coefficient of Variation (abs): {cv_isles:.1f}%")
    
    # Check concentration in specific regions
    tercile_1 = np.sum(norm_pos < 0.33) / len(norm_pos) * 100
    tercile_2 = np.sum((norm_pos >= 0.33) & (norm_pos < 0.67)) / len(norm_pos) * 100
    tercile_3 = np.sum(norm_pos >= 0.67) / len(norm_pos) * 100
    
    print(f"\n  Distribution by terciles:")
    print(f"    Lower third (0-33%):  {tercile_1:.1f}%")
    print(f"    Middle third (33-67%): {tercile_2:.1f}%")
    print(f"    Upper third (67-100%): {tercile_3:.1f}%")
    
    # Expected for uniform: 33.3% each
    max_deviation = max(abs(tercile_1 - 33.3), abs(tercile_2 - 33.3), abs(tercile_3 - 33.3))
    
    print(f"\n  Max deviation from uniform: {max_deviation:.1f}%")
    
    if max_deviation > 15:
        print("\n❌ HIGH OVERFITTING RISK:")
        print("   Lesions are strongly concentrated in specific slice regions.")
        print("   Model may learn to predict based on slice position!")
        print("\n   RECOMMENDATIONS:")
        print("   1. Use ONLY normalized slice positions for training")
        print("   2. Apply strong data augmentation (slice shuffling)")
        print("   3. Consider balanced sampling across slice positions")
        print("   4. Validate on randomly selected slices, not contiguous")
    elif max_deviation > 8:
        print("\n⚠️  MODERATE OVERFITTING RISK:")
        print("   Some concentration of lesions in middle slices.")
        print("\n   RECOMMENDATIONS:")
        print("   1. Use normalized slice positions")
        print("   2. Consider balanced sampling")
        print("   3. Monitor validation metrics carefully")
    else:
        print("\n✅ LOW OVERFITTING RISK:")
        print("   Lesions are relatively uniformly distributed.")
        print("   Safe to use standard slice extraction approach.")

def generate_detailed_report(isles_results, brats_results):
    """Generate a detailed markdown report."""
    
    report_path = OUTPUT_DIR / "slice_bias_report.md"
    
    with open(report_path, 'w') as f:
        f.write("# ISLES-2022 Slice Index Bias Analysis Report\n\n")
        f.write(f"**Generated:** {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}\n\n")
        
        f.write("## Executive Summary\n\n")
        
        norm_pos = np.array(isles_results["normalized_positions"])
        tercile_2 = np.sum((norm_pos >= 0.33) & (norm_pos < 0.67)) / len(norm_pos) * 100
        
        if tercile_2 > 45:
            f.write("⚠️ **MODERATE BIAS DETECTED**: Lesions concentrate in middle slices.\n\n")
        else:
            f.write("✅ **LOW BIAS**: Lesion distribution is relatively uniform.\n\n")
        
        f.write("## Key Statistics\n\n")
        f.write("### ISLES-2022\n\n")
        f.write("| Metric | Value |\n")
        f.write("|--------|-------|\n")
        f.write(f"| Total Cases Analyzed | {len(isles_results['cases'])} |\n")
        f.write(f"| Absolute Slice Range | {min(isles_results['absolute_lesion_slices'])} - {max(isles_results['absolute_lesion_slices'])} |\n")
        f.write(f"| Mean Normalized Position | {np.mean(norm_pos):.3f} |\n")
        f.write(f"| Std Dev | {np.std(norm_pos):.3f} |\n")
        f.write(f"| Lower Third (0-33%) | {np.sum(norm_pos < 0.33) / len(norm_pos) * 100:.1f}% |\n")
        f.write(f"| Middle Third (33-67%) | {tercile_2:.1f}% |\n")
        f.write(f"| Upper Third (67-100%) | {np.sum(norm_pos >= 0.67) / len(norm_pos) * 100:.1f}% |\n\n")
        
        f.write("## Visualizations\n\n")
        f.write("![Distribution Analysis](lesion_distribution_analysis.png)\n\n")
        f.write("![ISLES vs BraTS Comparison](isles_vs_brats_comparison.png)\n\n")
        
        f.write("## Recommendations\n\n")
        f.write("1. **Use normalized slice selection**: Sample slices based on relative position (0-1) rather than absolute index\n")
        f.write("2. **Balanced sampling**: Ensure training set has equal representation from different slice regions\n")
        f.write("3. **Data augmentation**: Consider slice-level augmentation to prevent positional overfitting\n")
        f.write("4. **Validation strategy**: Use leave-one-patient-out or stratified sampling\n\n")
    
    print(f"\n✅ Report saved: {report_path}")

def main():
    print("="*70)
    print("ISLES-2022 vs BraTS2020 SLICE BIAS COMPARISON")
    print("="*70)
    
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    # Analyze ISLES-2022
    isles_results = analyze_isles_detailed()
    
    # Analyze BraTS2020
    brats_results = None
    brats_df = None
    try:
        brats_results, brats_df = analyze_brats_from_csv()
    except Exception as e:
        print(f"Could not analyze BraTS2020: {e}")
    
    # Compare distributions
    compare_distributions(isles_results, brats_results, brats_df)
    
    # Statistical tests
    statistical_bias_test(isles_results, brats_results)
    
    # Generate report
    generate_detailed_report(isles_results, brats_results)
    
    print("\n" + "="*70)
    print("ANALYSIS COMPLETE")
    print("="*70)
    print(f"\nOutputs saved to: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
