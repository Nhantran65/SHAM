#!/usr/bin/env python3
"""Visualize samples from ISLES dataset to check normalization quality"""

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from pathlib import Path
import random

# Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
ISLES_TRAIN = PROJECT_ROOT / "datasets" / "isles2022_stratified" / "train"
OUTPUT_DIR = PROJECT_ROOT / "debug"

print("="*70)
print("CHECKING ISLES-2022 SAMPLE QUALITY")
print("="*70)

# Get all image files (not masks)
all_imgs = []
for subdir in ["positive", "negative"]:
    imgs = list((ISLES_TRAIN / subdir).glob("sub-strokecase*.png"))
    imgs = [p for p in imgs if "_mask" not in str(p)]
    all_imgs.extend([(p, subdir) for p in imgs])

print(f"\nFound {len(all_imgs)} total images")

if len(all_imgs) == 0:
    print("ERROR: No images found!")
    exit(1)

# Sample 6 random images
samples = random.sample(all_imgs, min(6, len(all_imgs)))

# Create visualization
fig, axes = plt.subplots(3, len(samples), figsize=(3*len(samples), 9))

for i, (img_path, label) in enumerate(samples):
    # Load image
    img = np.array(Image.open(img_path))
    
    # Load corresponding mask
    mask_path = img_path.parent / f"{img_path.stem}_mask.png"
    mask = np.array(Image.open(mask_path))
    
    # Row 1: Original image
    axes[0, i].imshow(img, cmap='gray', vmin=0, vmax=255)
    axes[0, i].set_title(f"{img_path.stem[:18]}\n{label}", fontsize=9)
    axes[0, i].axis('off')
    
    # Row 2: Mask
    axes[1, i].imshow(mask, cmap='Reds', vmin=0, vmax=255)
    axes[1, i].set_title(f"Mask: {np.count_nonzero(mask)} px", fontsize=9)
    axes[1, i].axis('off')
    
    # Row 3: Statistics text
    axes[2, i].text(0.5, 0.7, f"Image Stats:", ha='center', fontsize=10, fontweight='bold', transform=axes[2, i].transAxes)
    axes[2, i].text(0.5, 0.5, f"Min: {img.min()}", ha='center', fontsize=9, transform=axes[2, i].transAxes)
    axes[2, i].text(0.5, 0.35, f"Max: {img.max()}", ha='center', fontsize=9, transform=axes[2, i].transAxes)
    axes[2, i].text(0.5, 0.2, f"Mean: {img.mean():.1f}", ha='center', fontsize=9, transform=axes[2, i].transAxes)
    axes[2, i].text(0.5, 0.05, f"Non-0: {100*np.count_nonzero(img)/img.size:.1f}%", ha='center', fontsize=9, transform=axes[2, i].transAxes)
    axes[2, i].axis('off')

fig.suptitle("ISLES-2022 Sample Quality Check", fontsize=16, fontweight='bold', y=0.98)
plt.tight_layout()

output_path = OUTPUT_DIR / "isles2022_quality_check.png"
plt.savefig(output_path, dpi=150, bbox_inches='tight')
print(f"\n✅ Visualization saved: {output_path}")

# Print detailed stats
print("\n" + "="*70)
print("DETAILED STATISTICS (First 3 samples)")
print("="*70)
for img_path, label in samples[:3]:
    img = np.array(Image.open(img_path))
    mask_path = img_path.parent / f"{img_path.stem}_mask.png"
    mask = np.array(Image.open(mask_path))
    
    print(f"\n{img_path.name} ({label})")
    print(f"  Image: min={img.min()}, max={img.max()}, mean={img.mean():.1f}, std={img.std():.1f}")
    print(f"  Image shape: {img.shape}, dtype: {img.dtype}")
    print(f"  Non-zero pixels: {np.count_nonzero(img):,} / {img.size:,} ({100*np.count_nonzero(img)/img.size:.1f}%)")
    print(f"  Mask: min={mask.min()}, max={mask.max()}, non-zero={np.count_nonzero(mask):,} pixels")
    print(f"  Histogram (10 bins): {np.histogram(img, bins=10)[0]}")
