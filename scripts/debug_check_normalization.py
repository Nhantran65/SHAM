#!/usr/bin/env python3
"""Quick script to check normalization of saved images"""

import numpy as np
from PIL import Image
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Check ISLES samples
isles_dir = PROJECT_ROOT / "datasets" / "isles2022_stratified" / "train" / "positive"
isles_samples = list(isles_dir.glob("*.png"))[:5]

print("="*70)
print("ISLES-2022 SAMPLES")
print("="*70)
for img_path in isles_samples[:3]:
    img = np.array(Image.open(img_path))
    print(f"\n{img_path.name}")
    print(f"  Shape: {img.shape}")
    print(f"  Min: {img.min()}, Max: {img.max()}, Mean: {img.mean():.2f}")
    print(f"  Unique values: {len(np.unique(img))}")

# Check BraTS samples
brats_dir = PROJECT_ROOT / "debug" / "datasets" / "brats2020_stratified" / "train" / "positive"
brats_samples = list(brats_dir.glob("*.png"))[:5]

print("\n" + "="*70)
print("BRATS2020 SAMPLES")
print("="*70)
for img_path in brats_samples[:3]:
    img = np.array(Image.open(img_path))
    print(f"\n{img_path.name}")
    print(f"  Shape: {img.shape}")
    print(f"  Min: {img.min()}, Max: {img.max()}, Mean: {img.mean():.2f}")
    print(f"  Unique values: {len(np.unique(img))}")
