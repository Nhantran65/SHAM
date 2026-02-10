from PIL import Image
from pathlib import Path

# Check a few image/mask pairs
project_root = Path(__file__).resolve().parent.parent
pairs = [
    (
        str(project_root / "datasets" / "isles2022_stratified" / "train" / "positive" / "sub-strokecase0083_slice011.png"),
        str(project_root / "datasets" / "isles2022_stratified" / "train" / "positive" / "sub-strokecase0083_slice011_mask.png"),
    ),
]

for img_path, mask_path in pairs:
    try:
        img = Image.open(img_path)
        mask = Image.open(mask_path)
        print(f"\n{img_path.split('/')[-1]}")
        print(f"  Image size: {img.size}")
        print(f"  Mask size: {mask.size}")
        print(f"  Match: {'✅ YES' if img.size == mask.size else '❌ NO - MISMATCH!'}")
    except Exception as e:
        print(f"Error: {e}")
