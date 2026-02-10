#!/usr/bin/env python3
"""Test brain boundary detection on a few ISLES samples"""

import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt
from pathlib import Path

# Import from the main script
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from scripts.create_benchmark_datasets import find_brain_boundary, sample_stratified_brain_aware

ISLES_PATH = Path("/root/kiet/Research/SHAM/datasets/ISLES-2022/ISLES-2022")
OUTPUT_DIR = Path("/root/kiet/Research/SHAM/debug")

print("="*70)
print("TESTING BRAIN BOUNDARY DETECTION")
print("="*70)

# Test on 3 random cases
test_cases = sorted(list(ISLES_PATH.glob("sub-strokecase*")))[:3]

fig, axes = plt.subplots(len(test_cases), 4, figsize=(16, 4*len(test_cases)))

for idx, case_dir in enumerate(test_cases):
    if "derivatives" in str(case_dir):
        continue
    
    case_id = case_dir.name
    flair_path = case_dir / "ses-0001" / "anat" / f"{case_id}_ses-0001_FLAIR.nii"
    
    if not flair_path.exists():
        continue
    
    # Load volume
    flair = nib.load(str(flair_path)).get_fdata()
    total_slices = flair.shape[2]
    
    # Find brain boundary
    brain_start, brain_end = find_brain_boundary(flair)
    
    # Get stratified samples
    sample_indices = sample_stratified_brain_aware(brain_start, brain_end, n_samples=12)
    
    print(f"\n{case_id}")
    print(f"  Total slices: {total_slices}")
    print(f"  Brain boundary: {brain_start} - {brain_end} ({brain_end - brain_start} slices)")
    print(f"  Sampled indices: {sample_indices}")
    print(f"  Using {len(sample_indices)}/{total_slices} slices ({100*len(sample_indices)/total_slices:.1f}%)")
    
    # Visualize 4 key slices
    slices_to_show = [
        0,  # Very first slice (should be empty)
        brain_start,  # First brain slice
        sample_indices[len(sample_indices)//2],  # Middle sample
        total_slices - 1  # Last slice (should be empty)
    ]
    
    for col, slice_idx in enumerate(slices_to_show):
        img = flair[:, :, slice_idx]
        axes[idx, col].imshow(img, cmap='gray')
        
        # Mark if this slice is sampled
        is_sampled = slice_idx in sample_indices
        color = 'green' if is_sampled else 'red'
        marker = '✓ SAMPLED' if is_sampled else '✗ SKIPPED'
        
        axes[idx, col].set_title(
            f"Slice {slice_idx}\n{marker}\nMean: {img.mean():.1f}",
            fontsize=10,
            color=color,
            fontweight='bold'
        )
        axes[idx, col].axis('off')

plt.suptitle("Brain Boundary Detection Test - ISLES-2022", fontsize=16, fontweight='bold')
plt.tight_layout()

output_path = OUTPUT_DIR / "brain_boundary_test.png"
plt.savefig(output_path, dpi=150, bbox_inches='tight')
print(f"\n✅ Test visualization saved: {output_path}")
