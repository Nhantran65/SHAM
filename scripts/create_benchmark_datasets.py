#!/usr/bin/env python3
"""
Create Benchmark Datasets with Stratified Sampling

This script creates isolated benchmark datasets for ISLES-2022 and BraTS2020
using tumor-centric and stratified sampling to eliminate slice index bias.

Output: debug/datasets/{isles2022,brats2020}_stratified/{train,val,test}/
"""

import os
import sys
import numpy as np
import pandas as pd
import nibabel as nib
import h5py
import matplotlib.pyplot as plt
from pathlib import Path
from collections import defaultdict
import random
from PIL import Image
from sklearn.model_selection import train_test_split
from multiprocessing import Pool, cpu_count
from functools import partial

from src.utils.isles_dataset_split import create_isles2022_stratified_dataset

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent
ISLES_PATH = PROJECT_ROOT / "datasets" / "ISLES-2022" / "ISLES-2022"
BRATS_H5_PATH = PROJECT_ROOT / "datasets" / "brats2020" / "BraTS2020_training_data" / "content" / "data"
OUTPUT_DIR = PROJECT_ROOT / "debug" / "datasets"

# Sampling configuration
TRAIN_RATIO = 0.7
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Number of slices to sample per volume (stratified approach)
SLICES_PER_VOLUME = 16  # Slightly higher to reduce per-case sampling noise

# Number of parallel workers
# Use fewer workers for I/O-bound tasks (HDF5 reading)
NUM_WORKERS = min(16, max(1, int(cpu_count() * 0.2)))  # 20% of cores, max 16

RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)


def find_brain_boundary(volume, intensity_threshold=20, min_nonzero_ratio=0.10):
    """
    Find the start and end slice indices where brain tissue is present.
    
    Args:
        volume: 3D numpy array (H, W, D)
        intensity_threshold: Minimum mean intensity to consider as brain tissue
        min_nonzero_ratio: Minimum ratio of non-zero pixels to consider as brain
    
    Returns:
        (start_idx, end_idx): Tuple of slice indices containing brain tissue
    """
    num_slices = volume.shape[2]
    brain_slices = []
    
    for i in range(num_slices):
        slice_2d = volume[:, :, i]
        mean_intensity = slice_2d.mean()
        nonzero_ratio = np.count_nonzero(slice_2d) / slice_2d.size
        
        # Consider it brain tissue if it meets both criteria
        if mean_intensity > intensity_threshold and nonzero_ratio > min_nonzero_ratio:
            brain_slices.append(i)
    
    if len(brain_slices) == 0:
        # Fallback: use middle 60% of volume
        start = int(num_slices * 0.2)
        end = int(num_slices * 0.8)
        return start, end
    
    return brain_slices[0], brain_slices[-1]


def is_valid_brain_slice(img_slice, min_mean_intensity=15, min_std=5, min_nonzero_ratio=0.10):
    """
    Check if a single slice contains meaningful brain tissue.
    
    Args:
        img_slice: 2D numpy array
        min_mean_intensity: Minimum mean intensity
        min_std: Minimum standard deviation (to avoid uniform slices)
        min_nonzero_ratio: Minimum ratio of non-zero pixels
    
    Returns:
        True if slice has valid brain tissue
    """
    mean_intensity = img_slice.mean()
    std_dev = img_slice.std()
    nonzero_ratio = np.count_nonzero(img_slice) / img_slice.size
    
    # Must meet ALL criteria
    return (mean_intensity > min_mean_intensity and 
            std_dev > min_std and 
            nonzero_ratio > min_nonzero_ratio)


def normalize_image(img):
    """Normalize image to 0-255 range using percentile-based normalization."""
    img = img.astype(float)
    
    # Use percentile-based normalization for better contrast
    p2, p98 = np.percentile(img, (2, 98))
    
    if p98 > p2:
        img = np.clip(img, p2, p98)
        img = (img - p2) / (p98 - p2) * 255
    else:
        # Handle edge case: uniform intensity (all pixels same value)
        # This should rarely happen now with brain boundary detection
        img = np.full_like(img, 128)
    
    return img.astype(np.uint8)


def sample_stratified_brain_aware(brain_start, brain_end, n_samples=12):
    """
    Sample slices evenly across brain tissue region only.
    
    Args:
        brain_start: First slice index with brain tissue
        brain_end: Last slice index with brain tissue
        n_samples: Number of slices to sample
    
    Returns:
        List of slice indices within brain boundary
    """
    brain_range = brain_end - brain_start
    
    # If brain range is too small, sample all available slices
    if brain_range < n_samples:
        return list(range(brain_start, brain_end + 1))
    
    # Sample evenly within brain region (10% to 90% of brain range)
    positions = np.linspace(0.1, 0.9, n_samples)
    slice_indices = [int(brain_start + pos * brain_range) for pos in positions]
    
    # Ensure all indices are within brain boundary
    slice_indices = [max(brain_start, min(idx, brain_end)) for idx in slice_indices]
    
    return sorted(list(set(slice_indices)))  # Remove duplicates


def compute_isles_case_features(case_dict):
    """
    Compute case-level features for stratified case split.

    Features:
    - has_lesion: whether any positive mask slice exists
    - pos_rate: fraction of positive slices within brain boundary
    - lesion_center: mean lesion position normalized inside brain boundary
    """
    flair = nib.load(str(case_dict["flair"])).get_fdata()
    mask = nib.load(str(case_dict["mask"])).get_fdata()

    min_slices = min(flair.shape[2], mask.shape[2])
    flair = flair[:, :, :min_slices]
    mask = mask[:, :, :min_slices]

    brain_start, brain_end = find_brain_boundary(flair)
    brain_slice_indices = list(range(brain_start, brain_end + 1))

    if not brain_slice_indices:
        return {"has_lesion": 0, "pos_rate": 0.0, "lesion_center": 0.5}

    positive_indices = [idx for idx in brain_slice_indices if mask[:, :, idx].sum() > 0]
    has_lesion = int(len(positive_indices) > 0)
    pos_rate = len(positive_indices) / len(brain_slice_indices)

    # If a case has no positive slice, keep center at neutral value.
    if has_lesion:
        denom = max(1, brain_end - brain_start)
        lesion_center = float(np.mean([(idx - brain_start) / denom for idx in positive_indices]))
    else:
        lesion_center = 0.5

    return {
        "has_lesion": has_lesion,
        "pos_rate": float(pos_rate),
        "lesion_center": float(lesion_center),
    }


def build_isles_stratify_labels(cases):
    """
    Build robust stratification labels from case-level lesion profile.
    """
    features = [compute_isles_case_features(case) for case in cases]
    df = pd.DataFrame(features)

    # Quantile bins make split robust to skewed distributions.
    pos_bins = pd.qcut(df["pos_rate"], q=3, labels=False, duplicates="drop")

    pos_bins = pd.Series(pos_bins).fillna(0).astype(int)
    has_lesion = df["has_lesion"].astype(int)

    # Keep stratification simple to avoid over-constraining split difficulty.
    labels = [f"h{h}_p{p}" for h, p in zip(has_lesion, pos_bins)]

    # Merge rare strata to avoid train_test_split stratify errors.
    counts = pd.Series(labels).value_counts()
    labels = [label if counts[label] >= 3 else "rare" for label in labels]
    return labels


def process_isles_volume(case_dict, output_splits, dataset_name="isles2022"):
    """
    Process a single ISLES-2022 volume using brain-aware stratified sampling.
    
    Args:
        case_dict: Dict with 'id', 'flair', 'mask' paths
        output_splits: Dict mapping split name to output directory
        dataset_name: Name of the dataset
    
    Returns:
        List of extracted slice metadata
    """
    case_id = case_dict["id"]
    flair = nib.load(str(case_dict["flair"])).get_fdata()
    mask = nib.load(str(case_dict["mask"])).get_fdata()
    
    # Ensure volumes have the same shape
    min_slices = min(flair.shape[2], mask.shape[2])
    flair = flair[:, :, :min_slices]
    mask = mask[:, :, :min_slices]
    
    # Find brain tissue boundaries
    brain_start, brain_end = find_brain_boundary(flair)
    
    # Stratified sampling within brain region only
    slice_indices = sample_stratified_brain_aware(brain_start, brain_end, SLICES_PER_VOLUME)
    
    extracted_slices = []
    
    for slice_idx in slice_indices:
        # Extract slice
        img_slice = flair[:, :, slice_idx]
        mask_slice = mask[:, :, slice_idx]
        
        # Validate slice has brain tissue
        if not is_valid_brain_slice(img_slice):
            continue  # Skip empty/uniform slices
        
        # Determine label
        label = 1 if mask_slice.sum() > 0 else 0
        
        # Calculate relative position inside brain boundary only.
        denom = max(1, brain_end - brain_start)
        rel_pos = (slice_idx - brain_start) / denom
        rel_pos = float(np.clip(rel_pos, 0.0, 1.0))
        
        # Determine which region this slice belongs to
        if rel_pos < 0.33:
            region = "lower"
        elif rel_pos < 0.67:
            region = "middle"
        else:
            region = "upper"
        
        extracted_slices.append({
            "volume_id": case_id,
            "slice_idx": slice_idx,
            "relative_pos": rel_pos,
            "region": region,
            "label": label,
            "img": img_slice,
            "mask": mask_slice
        })
    
    return extracted_slices


def process_brats_virtual_volume(volume_id, slice_files, output_splits, dataset_name="brats2020"):
    """
    Process a BraTS "virtual volume" by grouping HDF5 slice files.
    
    BraTS data is pre-processed, so we skip expensive brain boundary scanning
    and just use middle 60% of volume with per-slice validation.
    
    Args:
        volume_id: Volume ID (e.g., 185)
        slice_files: List of paths to .h5 files for this volume
        output_splits: Dict mapping split name to output directory
        dataset_name: Name of the dataset
    
    Returns:
        List of extracted slice metadata
    """
    # Sort slice files by slice index
    slice_files = sorted(slice_files, key=lambda x: int(x.stem.split('_')[-1]))
    total_slices = len(slice_files)
    
    # For BraTS: skip brain boundary detection (too slow!)
    # Use middle 60% of volume (pre-processed data is already clean)
    brain_start = int(total_slices * 0.2)
    brain_end = int(total_slices * 0.8)
    
    # Stratified sampling within brain region
    sample_indices = sample_stratified_brain_aware(brain_start, brain_end, SLICES_PER_VOLUME)
    
    extracted_slices = []
    
    for sample_idx in sample_indices:
        h5_file = slice_files[sample_idx]
        
        try:
            with h5py.File(h5_file, 'r') as f:
                # BraTS H5 format: typically has 'flair', 't1', 't2', 't1ce', 'seg'
                # Use FLAIR channel if available, otherwise first available modality
                if 'flair' in f:
                    img_slice = f['flair'][:]
                elif 'image' in f:
                    img_slice = f['image'][:]
                else:
                    # Take first available key
                    keys = list(f.keys())
                    img_slice = f[keys[0]][:]
                
                # Get mask/segmentation
                if 'seg' in f:
                    mask_slice = f['seg'][:]
                elif 'mask' in f:
                    mask_slice = f['mask'][:]
                else:
                    # No mask found, skip
                    continue
            
            # Squeeze to 2D if needed
            while img_slice.ndim > 2:
                img_slice = img_slice.squeeze()
            while mask_slice.ndim > 2:
                mask_slice = mask_slice.squeeze()
            
            # If still multi-dimensional (e.g., multi-channel), take first channel
            if img_slice.ndim > 2:
                img_slice = img_slice[:, :, 0]
            if mask_slice.ndim > 2:
                mask_slice = mask_slice[:, :, 0]
            
            # Ensure we have valid 2D images
            if img_slice.ndim != 2 or mask_slice.ndim != 2:
                print(f"Warning: Skipping slice with invalid dimensions - img: {img_slice.shape}, mask: {mask_slice.shape}")
                continue
            
            # Determine label (any mask pixel > 0 means tumor present)
            label = 1 if mask_slice.sum() > 0 else 0
            
            # Calculate relative position
            rel_pos = sample_idx / total_slices
            
            # Determine region
            if rel_pos < 0.33:
                region = "lower"
            elif rel_pos < 0.67:
                region = "middle"
            else:
                region = "upper"
            
            extracted_slices.append({
                "volume_id": f"volume_{volume_id}",
                "slice_idx": sample_idx,
                "relative_pos": rel_pos,
                "region": region,
                "label": label,
                "img": img_slice,
                "mask": mask_slice
            })
            
        except Exception as e:
            print(f"Error processing {h5_file}: {e}")
            continue
    
    return extracted_slices


def save_slices(slices, split, dataset_name, output_dir):
    """Save extracted slices to disk and create a CSV manifest."""
    split_dir = output_dir / f"{dataset_name}_stratified" / split
    split_dir.mkdir(parents=True, exist_ok=True)
    
    # Create subdirectories for positive and negative samples
    (split_dir / "positive").mkdir(exist_ok=True)
    (split_dir / "negative").mkdir(exist_ok=True)
    
    manifest_rows = []
    
    for i, slice_data in enumerate(slices):
        volume_id = slice_data["volume_id"]
        slice_idx = slice_data["slice_idx"]
        label = slice_data["label"]
        rel_pos = slice_data["relative_pos"]
        region = slice_data["region"]
        
        # Determine subdirectory
        subdir = "positive" if label == 1 else "negative"
        
        # Save image
        img_filename = f"{volume_id}_slice{slice_idx:03d}.png"
        img_path = split_dir / subdir / img_filename
        
        img = normalize_image(slice_data["img"])
        # Ensure grayscale (mode='L')
        Image.fromarray(img, mode='L').save(img_path)
        
        # Save mask (optional, for XAI evaluation later)
        mask_filename = f"{volume_id}_slice{slice_idx:03d}_mask.png"
        mask_path = split_dir / subdir / mask_filename
        mask = (slice_data["mask"] > 0).astype(np.uint8) * 255
        
        # CRITICAL: Resize mask to match image dimensions if needed
        if mask.shape != img.shape:
            mask_pil = Image.fromarray(mask, mode='L')
            mask_pil = mask_pil.resize(img.shape[::-1], Image.NEAREST)  # Use NEAREST to preserve binary values
            mask = np.array(mask_pil)
        
        # Ensure grayscale (mode='L')
        Image.fromarray(mask, mode='L').save(mask_path)
        
        # Add to manifest
        manifest_rows.append({
            "image_path": str(img_path.relative_to(output_dir)),
            "mask_path": str(mask_path.relative_to(output_dir)),
            "label": label,
            "volume_id": volume_id,
            "slice_idx": slice_idx,
            "relative_pos": f"{rel_pos:.3f}",
            "region": region
        })
    
    # Save manifest CSV
    manifest_df = pd.DataFrame(manifest_rows)
    manifest_path = split_dir / f"{split}_manifest.csv"
    manifest_df.to_csv(manifest_path, index=False)
    
    print(f"  Saved {len(slices)} slices to {split_dir}")
    print(f"  Manifest: {manifest_path}")
    
    return manifest_df


def plot_distribution(all_slices, dataset_name, output_dir):
    """Generate distribution plots to verify uniformity."""
    # Extract relative positions
    rel_positions = [s["relative_pos"] for s in all_slices]
    labels = [s["label"] for s in all_slices]
    regions = [s["region"] for s in all_slices]
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 1. Histogram of relative positions
    ax1 = axes[0, 0]
    ax1.hist(rel_positions, bins=20, edgecolor='black', alpha=0.7, color='steelblue')
    ax1.set_xlabel("Normalized Slice Position (0-1)", fontsize=11)
    ax1.set_ylabel("Count", fontsize=11)
    ax1.set_title(f"{dataset_name.upper()}: Slice Distribution (Stratified)", fontsize=12, fontweight='bold')
    ax1.axhline(y=len(rel_positions)/20, color='red', linestyle='--', label='Expected (uniform)')
    ax1.legend()
    
    # 2. Tercile distribution
    ax2 = axes[0, 1]
    tercile_counts = {
        "Lower (0-33%)": sum(1 for r in rel_positions if r < 0.33),
        "Middle (33-67%)": sum(1 for r in rel_positions if 0.33 <= r < 0.67),
        "Upper (67-100%)": sum(1 for r in rel_positions if r >= 0.67)
    }
    ax2.bar(tercile_counts.keys(), tercile_counts.values(), color=['coral', 'skyblue', 'lightgreen'])
    ax2.set_ylabel("Count", fontsize=11)
    ax2.set_title("Distribution by Brain Region", fontsize=12, fontweight='bold')
    ax2.axhline(y=len(rel_positions)/3, color='red', linestyle='--', label='Expected (33.3%)')
    ax2.legend()
    
    # 3. Label distribution
    ax3 = axes[1, 0]
    label_counts = {
        "Negative (0)": sum(1 for l in labels if l == 0),
        "Positive (1)": sum(1 for l in labels if l == 1)
    }
    ax3.bar(label_counts.keys(), label_counts.values(), color=['gray', 'red'])
    ax3.set_ylabel("Count", fontsize=11)
    ax3.set_title("Label Distribution", fontsize=12, fontweight='bold')
    
    # 4. Region breakdown by label
    ax4 = axes[1, 1]
    region_label = defaultdict(lambda: {"positive": 0, "negative": 0})
    for r, l in zip(regions, labels):
        if l == 1:
            region_label[r]["positive"] += 1
        else:
            region_label[r]["negative"] += 1
    
    regions_sorted = sorted(region_label.keys())
    pos_counts = [region_label[r]["positive"] for r in regions_sorted]
    neg_counts = [region_label[r]["negative"] for r in regions_sorted]
    
    x = np.arange(len(regions_sorted))
    width = 0.35
    ax4.bar(x - width/2, neg_counts, width, label='Negative', color='gray')
    ax4.bar(x + width/2, pos_counts, width, label='Positive', color='red')
    ax4.set_xlabel("Brain Region", fontsize=11)
    ax4.set_ylabel("Count", fontsize=11)
    ax4.set_title("Label Distribution by Region", fontsize=12, fontweight='bold')
    ax4.set_xticks(x)
    ax4.set_xticklabels(regions_sorted)
    ax4.legend()
    
    plt.tight_layout()
    plot_path = output_dir / f"{dataset_name}_distribution.png"
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"\n✅ Distribution plot saved: {plot_path}")


def main_isles():
    """Process ISLES-2022 dataset via official utility module."""
    print("\n" + "=" * 70)
    print("PROCESSING ISLES-2022 DATASET")
    print("=" * 70)
    print(f"Using {NUM_WORKERS} parallel workers")

    summary = create_isles2022_stratified_dataset(
        isles_root=ISLES_PATH,
        output_root=PROJECT_ROOT / "datasets",
        train_ratio=TRAIN_RATIO,
        val_ratio=VAL_RATIO,
        test_ratio=TEST_RATIO,
        slices_per_volume=SLICES_PER_VOLUME,
        random_seed=RANDOM_SEED,
        num_workers=NUM_WORKERS,
    )

    print(
        f"Split: {summary['cases_train']} train, "
        f"{summary['cases_val']} val, {summary['cases_test']} test"
    )
    print(f"\n✅ ISLES-2022 processing complete! Total: {summary['slices_total']} slices")


def main_brats():
    """Process BraTS2020 dataset with multiprocessing."""
    print("\n" + "="*70)
    print("PROCESSING BRATS2020 DATASET")
    print("="*70)
    print(f"Using {NUM_WORKERS} parallel workers")
    
    # Group H5 files by volume ID
    volume_files = defaultdict(list)
    
    for h5_file in BRATS_H5_PATH.glob("volume_*_slice_*.h5"):
        # Parse: volume_XXX_slice_YYY.h5
        parts = h5_file.stem.split('_')
        if len(parts) >= 4:
            volume_id = parts[1]  # e.g., "185"
            volume_files[volume_id].append(h5_file)
    
    print(f"Found {len(volume_files)} volumes")
    
    # Split volumes into train/val/test
    volume_ids = list(volume_files.keys())
    train_vols, temp_vols = train_test_split(volume_ids, test_size=(VAL_RATIO + TEST_RATIO), random_state=RANDOM_SEED)
    val_vols, test_vols = train_test_split(temp_vols, test_size=TEST_RATIO/(VAL_RATIO + TEST_RATIO), random_state=RANDOM_SEED)
    
    print(f"Split: {len(train_vols)} train, {len(val_vols)} val, {len(test_vols)} test")
    
    # Process each split with multiprocessing
    output_splits = {
        "train": OUTPUT_DIR / "brats2020_stratified" / "train",
        "val": OUTPUT_DIR / "brats2020_stratified" / "val",
        "test": OUTPUT_DIR / "brats2020_stratified" / "test"
    }
    
    all_extracted = []
    
    for split_name, vols_split in [("train", train_vols), ("val", val_vols), ("test", test_vols)]:
        print(f"\nProcessing {split_name} split with {len(vols_split)} volumes...")
        print(f"  Estimated {len(vols_split) * 12} slices to extract")
        
        # Prepare args for parallel processing
        vol_args = [(vol_id, volume_files[vol_id], output_splits, "brats2020") for vol_id in vols_split]
        
        # Parallel process volumes with progress tracking
        print(f"  Starting parallel processing with {NUM_WORKERS} workers...")
        with Pool(NUM_WORKERS) as pool:
            results = pool.starmap(process_brats_virtual_volume, vol_args)
        print(f"  ✓ Parallel processing complete")
        
        # Flatten results
        split_slices = []
        for slices in results:
            split_slices.extend(slices)
            all_extracted.extend(slices)
        
        print(f"  Extracted {len(split_slices)} valid slices from {len(vols_split)} volumes")
        
        # Save slices
        save_slices(split_slices, split_name, "brats2020", OUTPUT_DIR)
    
    # Generate distribution plot
    plot_distribution(all_extracted, "brats2020", OUTPUT_DIR)
    
    print(f"\n✅ BraTS2020 processing complete! Total: {len(all_extracted)} slices")


if __name__ == "__main__":
    print("="*70)
    print("CREATING BENCHMARK DATASETS WITH STRATIFIED SAMPLING")
    print("="*70)
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"ISLES-2022 source: {ISLES_PATH}")
    print(f"BraTS2020 source: {BRATS_H5_PATH}")
    print(f"Train/Val/Test split: {TRAIN_RATIO:.0%}/{VAL_RATIO:.0%}/{TEST_RATIO:.0%}")
    
    # Create output directory
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    # Process both datasets
    main_isles()
    main_brats()
    
    print("\n" + "="*70)
    print("ALL DATASETS CREATED SUCCESSFULLY!")
    print("="*70)
    print(f"\nOutput location: {OUTPUT_DIR}")
    print("\nNext steps:")
    print("1. Check the distribution plots to verify uniformity")
    print("2. Use the CSV manifests to train your models")
    print("3. Compare F1 scores with previous baseline (0.65)")
