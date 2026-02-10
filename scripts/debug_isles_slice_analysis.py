#!/usr/bin/env python3
"""
ISLES-2022 Slice Index Bias Analysis

This script investigates whether lesions appear at consistent slice positions
across patients, which could cause the model to overfit to slice index
rather than actual pathology.

Analysis includes:
1. Lesion presence distribution by normalized slice position
2. Lesion volume distribution across slices
3. Visual examples from different slice positions
4. Statistical analysis of lesion localization patterns
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import nibabel as nib
from collections import defaultdict
import random

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent
DATASET_PATH = PROJECT_ROOT / "datasets" / "ISLES-2022" / "ISLES-2022"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "isles_analysis"

def load_nifti(path):
    """Load a NIfTI file and return the data array."""
    img = nib.load(str(path))
    return img.get_fdata()

def find_all_cases():
    """Find all available cases with both FLAIR and mask."""
    cases = []
    for subdir in sorted(DATASET_PATH.glob("sub-strokecase*")):
        if subdir.is_dir() and "derivatives" not in str(subdir):
            case_id = subdir.name
            flair_path = subdir / "ses-0001" / "anat" / f"{case_id}_ses-0001_FLAIR.nii"
            mask_path = DATASET_PATH / "derivatives" / case_id / "ses-0001" / f"{case_id}_ses-0001_msk.nii"
            
            if flair_path.exists() and mask_path.exists():
                cases.append({
                    "id": case_id,
                    "flair": flair_path,
                    "mask": mask_path
                })
    return cases

def analyze_lesion_distribution(cases, max_cases=50):
    """
    Analyze the distribution of lesions across normalized slice positions.
    
    Args:
        cases: List of case dictionaries
        max_cases: Maximum number of cases to analyze (for speed)
    
    Returns:
        Dictionary with analysis results
    """
    print(f"\n{'='*60}")
    print("ANALYZING LESION DISTRIBUTION BY SLICE POSITION")
    print(f"{'='*60}\n")
    
    # Store results
    results = {
        "normalized_positions": [],  # Where lesions appear (0-1 normalized)
        "lesion_volumes_per_slice": [],  # Volume at each slice
        "total_slices_per_case": [],
        "lesion_start_normalized": [],  # Where lesion starts
        "lesion_end_normalized": [],    # Where lesion ends
        "case_details": []
    }
    
    sample_cases = random.sample(cases, min(max_cases, len(cases)))
    
    for i, case in enumerate(sample_cases):
        print(f"[{i+1}/{len(sample_cases)}] Processing {case['id']}...")
        
        try:
            # Load mask
            mask = load_nifti(case["mask"])
            total_slices = mask.shape[2]
            
            # Analyze each slice
            lesion_slices = []
            slice_volumes = []
            
            for z in range(total_slices):
                slice_mask = mask[:, :, z]
                lesion_volume = np.sum(slice_mask > 0)
                slice_volumes.append(lesion_volume)
                
                if lesion_volume > 0:
                    normalized_pos = z / total_slices
                    lesion_slices.append(normalized_pos)
                    results["normalized_positions"].append(normalized_pos)
            
            if lesion_slices:
                results["lesion_start_normalized"].append(min(lesion_slices))
                results["lesion_end_normalized"].append(max(lesion_slices))
            
            results["total_slices_per_case"].append(total_slices)
            results["lesion_volumes_per_slice"].append(slice_volumes)
            results["case_details"].append({
                "id": case["id"],
                "total_slices": total_slices,
                "lesion_slices_count": len(lesion_slices),
                "lesion_range": (min(lesion_slices), max(lesion_slices)) if lesion_slices else None
            })
            
        except Exception as e:
            print(f"  Error processing {case['id']}: {e}")
    
    return results

def visualize_distribution(results, output_dir):
    """Create visualizations of the lesion distribution analysis."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    # 1. Histogram of normalized lesion positions
    ax1 = axes[0, 0]
    ax1.hist(results["normalized_positions"], bins=20, edgecolor='black', alpha=0.7, color='steelblue')
    ax1.set_xlabel("Normalized Slice Position (0=bottom, 1=top)", fontsize=12)
    ax1.set_ylabel("Number of Lesion-Containing Slices", fontsize=12)
    ax1.set_title("Distribution of Lesions by Slice Position\n(Potential Bias Check)", fontsize=14, fontweight='bold')
    ax1.axvline(x=0.5, color='red', linestyle='--', label='Midpoint')
    ax1.legend()
    
    # Add warning annotation if biased
    positions = np.array(results["normalized_positions"])
    mean_pos = np.mean(positions)
    std_pos = np.std(positions)
    ax1.annotate(f"Mean: {mean_pos:.3f}\nStd: {std_pos:.3f}", 
                 xy=(0.02, 0.98), xycoords='axes fraction',
                 verticalalignment='top', fontsize=10,
                 bbox=dict(boxstyle='round', facecolor='wheat'))
    
    # 2. Lesion start and end positions
    ax2 = axes[0, 1]
    starts = results["lesion_start_normalized"]
    ends = results["lesion_end_normalized"]
    
    # Plot as range bars
    for i, (s, e) in enumerate(zip(starts, ends)):
        ax2.plot([s, e], [i, i], 'b-', linewidth=2, alpha=0.5)
        ax2.plot(s, i, 'go', markersize=4)
        ax2.plot(e, i, 'ro', markersize=4)
    
    ax2.set_xlabel("Normalized Slice Position", fontsize=12)
    ax2.set_ylabel("Case Index", fontsize=12)
    ax2.set_title("Lesion Extent per Case\n(Green=Start, Red=End)", fontsize=14, fontweight='bold')
    ax2.set_xlim(0, 1)
    
    # 3. Total slices distribution
    ax3 = axes[1, 0]
    ax3.hist(results["total_slices_per_case"], bins=15, edgecolor='black', alpha=0.7, color='coral')
    ax3.set_xlabel("Number of Slices per Volume", fontsize=12)
    ax3.set_ylabel("Number of Cases", fontsize=12)
    ax3.set_title("Distribution of Volume Sizes\n(Slice Count Variability)", fontsize=14, fontweight='bold')
    
    avg_slices = np.mean(results["total_slices_per_case"])
    ax3.axvline(x=avg_slices, color='red', linestyle='--', label=f'Mean: {avg_slices:.0f}')
    ax3.legend()
    
    # 4. Lesion coverage per case
    ax4 = axes[1, 1]
    coverage = [(e - s) * 100 for s, e in zip(starts, ends)]
    ax4.hist(coverage, bins=15, edgecolor='black', alpha=0.7, color='mediumseagreen')
    ax4.set_xlabel("Lesion Coverage (% of volume)", fontsize=12)
    ax4.set_ylabel("Number of Cases", fontsize=12)
    ax4.set_title("Lesion Spread Across Volume\n(Higher = More Slices Affected)", fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(output_dir / "lesion_distribution_analysis.png", dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"\n✅ Saved distribution plot to: {output_dir / 'lesion_distribution_analysis.png'}")
    
    return output_dir / "lesion_distribution_analysis.png"

def visualize_sample_slices(cases, output_dir, num_cases=5, slices_per_case=6):
    """
    Visualize sample slices from different positions to check for patterns.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    sample_cases = random.sample(cases, min(num_cases, len(cases)))
    
    for case in sample_cases:
        print(f"Visualizing {case['id']}...")
        
        try:
            flair = load_nifti(case["flair"])
            mask = load_nifti(case["mask"])
            
            total_slices = flair.shape[2]
            
            # Find slices with lesions
            lesion_slices = []
            for z in range(total_slices):
                if np.sum(mask[:, :, z] > 0) > 0:
                    lesion_slices.append(z)
            
            if not lesion_slices:
                print(f"  No lesion found in {case['id']}, skipping...")
                continue
            
            # Select slices to visualize
            # Include: start, middle, end of lesion + some non-lesion slices
            selected_slices = []
            
            # Non-lesion slices (before and after lesion)
            if lesion_slices[0] > 5:
                selected_slices.append(("Before Lesion", lesion_slices[0] - 5))
            
            # Lesion slices
            selected_slices.append(("Lesion Start", lesion_slices[0]))
            mid_idx = len(lesion_slices) // 2
            selected_slices.append(("Lesion Middle", lesion_slices[mid_idx]))
            selected_slices.append(("Lesion End", lesion_slices[-1]))
            
            # Non-lesion after
            if lesion_slices[-1] < mask.shape[2] - 5:
                selected_slices.append(("After Lesion", min(lesion_slices[-1] + 5, mask.shape[2] - 1)))
            
            # Create visualization
            n_cols = len(selected_slices)
            fig, axes = plt.subplots(2, n_cols, figsize=(4*n_cols, 8))
            
            for col, (label, z) in enumerate(selected_slices):
                # FLAIR slice
                ax_flair = axes[0, col] if n_cols > 1 else axes[0]
                ax_flair.imshow(flair[:, :, z].T, cmap='gray', origin='lower')
                ax_flair.set_title(f"{label}\nSlice {z}/{total_slices}\n({z/total_slices*100:.1f}%)", fontsize=10)
                ax_flair.axis('off')
                
                # Mask overlay
                ax_mask = axes[1, col] if n_cols > 1 else axes[1]
                ax_mask.imshow(flair[:, :, z].T, cmap='gray', origin='lower')
                mask_slice = mask[:, :, z].T
                if np.sum(mask_slice > 0) > 0:
                    ax_mask.imshow(mask_slice, cmap='Reds', alpha=0.5, origin='lower')
                    lesion_area = np.sum(mask_slice > 0)
                    ax_mask.set_title(f"+ Lesion Mask\nArea: {lesion_area} px", fontsize=10)
                else:
                    ax_mask.set_title("No Lesion", fontsize=10)
                ax_mask.axis('off')
            
            fig.suptitle(f"{case['id']} - Lesion Location Analysis\nLesion slices: {lesion_slices[0]}-{lesion_slices[-1]} ({len(lesion_slices)} slices with lesion)", 
                        fontsize=12, fontweight='bold')
            plt.tight_layout()
            plt.savefig(output_dir / f"{case['id']}_slice_analysis.png", dpi=150, bbox_inches='tight')
            plt.close()
            
        except Exception as e:
            print(f"  Error: {e}")
    
    print(f"\n✅ Saved sample visualizations to: {output_dir}")

def print_statistical_summary(results):
    """Print a statistical summary of the analysis."""
    print(f"\n{'='*60}")
    print("STATISTICAL SUMMARY - SLICE INDEX BIAS ANALYSIS")
    print(f"{'='*60}\n")
    
    positions = np.array(results["normalized_positions"])
    
    print(f"📊 Analyzed {len(results['case_details'])} cases\n")
    
    print("=" * 40)
    print("LESION POSITION STATISTICS")
    print("=" * 40)
    print(f"  Mean normalized position:    {np.mean(positions):.3f}")
    print(f"  Std deviation:               {np.std(positions):.3f}")
    print(f"  Min position:                {np.min(positions):.3f}")
    print(f"  Max position:                {np.max(positions):.3f}")
    print(f"  Median position:             {np.median(positions):.3f}")
    
    # Check for bias
    print("\n" + "=" * 40)
    print("BIAS ASSESSMENT")
    print("=" * 40)
    
    # Divide into quartiles
    q1 = np.sum(positions < 0.25) / len(positions) * 100
    q2 = np.sum((positions >= 0.25) & (positions < 0.5)) / len(positions) * 100
    q3 = np.sum((positions >= 0.5) & (positions < 0.75)) / len(positions) * 100
    q4 = np.sum(positions >= 0.75) / len(positions) * 100
    
    print(f"  Bottom quarter (0-25%):      {q1:.1f}%")
    print(f"  Lower middle (25-50%):       {q2:.1f}%")
    print(f"  Upper middle (50-75%):       {q3:.1f}%")
    print(f"  Top quarter (75-100%):       {q4:.1f}%")
    
    # Determine bias level
    max_diff = max(abs(q1-25), abs(q2-25), abs(q3-25), abs(q4-25))
    
    print("\n" + "=" * 40)
    print("VERDICT")
    print("=" * 40)
    
    if max_diff < 10:
        print("  ✅ LOW BIAS RISK")
        print("  Lesions are relatively uniformly distributed across slice positions.")
        print("  Model is less likely to learn slice index as a shortcut.")
    elif max_diff < 20:
        print("  ⚠️  MODERATE BIAS RISK")
        print("  Some concentration of lesions in certain regions.")
        print("  Consider data augmentation or normalized sampling.")
    else:
        print("  ❌ HIGH BIAS RISK")
        print("  Strong concentration of lesions in specific slice regions.")
        print("  Model may learn to predict based on slice position!")
        print("  RECOMMENDATION: Use normalized slice sampling or slice augmentation.")
    
    # Volume size variability
    print("\n" + "=" * 40)
    print("VOLUME SIZE VARIABILITY")
    print("=" * 40)
    slices = results["total_slices_per_case"]
    print(f"  Min slices per volume:       {min(slices)}")
    print(f"  Max slices per volume:       {max(slices)}")
    print(f"  Mean slices per volume:      {np.mean(slices):.1f}")
    print(f"  Std deviation:               {np.std(slices):.1f}")
    
    cv = np.std(slices) / np.mean(slices) * 100
    print(f"  Coefficient of variation:    {cv:.1f}%")
    
    if cv > 30:
        print("\n  ⚠️  High variability in volume sizes!")
        print("  This increases the need for normalized slice sampling.")
    else:
        print("\n  ✅ Reasonable consistency in volume sizes.")

def main():
    print("=" * 60)
    print("ISLES-2022 SLICE INDEX BIAS INVESTIGATION")
    print("=" * 60)
    print("\nThis script checks if lesions appear at consistent slice")
    print("positions, which could cause model overfitting to slice index.\n")
    
    # Create output directory
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    # Find all cases
    print("Finding available cases...")
    cases = find_all_cases()
    print(f"Found {len(cases)} cases with both FLAIR and mask\n")
    
    if len(cases) == 0:
        print("ERROR: No valid cases found!")
        return
    
    # Analyze distribution
    results = analyze_lesion_distribution(cases, max_cases=50)
    
    # Print statistical summary
    print_statistical_summary(results)
    
    # Create visualizations
    print("\n" + "=" * 60)
    print("GENERATING VISUALIZATIONS")
    print("=" * 60)
    
    plot_path = visualize_distribution(results, OUTPUT_DIR)
    visualize_sample_slices(cases, OUTPUT_DIR / "sample_slices", num_cases=5)
    
    print(f"\n{'='*60}")
    print("ANALYSIS COMPLETE")
    print(f"{'='*60}")
    print(f"\nOutput saved to: {OUTPUT_DIR}")
    print(f"Main plot: {plot_path}")

if __name__ == "__main__":
    main()
