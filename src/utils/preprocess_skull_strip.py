
import sys
import shutil
import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm
import torch

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_ROOT = PROJECT_ROOT / 'datasets/brisc2025'
OUTPUT_ROOT = PROJECT_ROOT / 'datasets/brisc2025_stripped'

def skull_strip_and_crop(image, mask=None):
    """
    Perform skull stripping and cropping on image (and optional mask).
    Returns processed image, mask, and success flag.
    """
    if image is None:
        return None, None, False

    # Convert to grayscale for contour detection
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
        
    # 1. Binarize
    ret, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # 2. Morphological cleanup
    kernel = np.ones((3, 3), np.uint8)
    opening = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=2)
    sure_bg = cv2.dilate(opening, kernel, iterations=3)

    # 3. Find largest contour
    contours, _ = cv2.findContours(sure_bg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if not contours:
        return image, mask, False

    largest_contour = max(contours, key=cv2.contourArea)
    
    # Create mask for skull stripping
    skull_mask = np.zeros_like(gray)
    cv2.drawContours(skull_mask, [largest_contour], -1, (255), thickness=cv2.FILLED)
    
    # Apply mask to image
    masked_img = cv2.bitwise_and(image, image, mask=skull_mask)
    
    # Get Bounding Box
    x, y, w, h = cv2.boundingRect(largest_contour)
    
    # Padding
    pad = 0
    h_img, w_img = gray.shape
    x = max(0, x - pad)
    y = max(0, y - pad)
    w = min(w_img - x, w + 2*pad)
    h = min(h_img - y, h + 2*pad)
    
    # Crop Image
    cropped_img = masked_img[y:y+h, x:x+w]
    
    # Crop Mask if provided
    cropped_mask = None
    if mask is not None:
        cropped_mask = mask[y:y+h, x:x+w]
        
    return cropped_img, cropped_mask, True

def process_dataset():
    print(f"[INFO] Starting preprocessing...")
    print(f"[INFO] Source: {DATA_ROOT}")
    print(f"[INFO] Target: {OUTPUT_ROOT}")
    
    if OUTPUT_ROOT.exists():
        print(f"[WARN] Target directory exists. Merging/Overwriting...")
    
    # Walk through the dataset
    files = list(DATA_ROOT.rglob('*'))
    image_extensions = {'.jpg', '.jpeg', '.png'}
    
    # Count images for tqdm
    images_to_process = [f for f in files if f.suffix.lower() in image_extensions]
    
    # Map for Segmentation Task: Image Stem -> Crop Coordinates (x, y, w, h)
    # Actually, we process Image first, then Mask.
    # But files are processed in arbitrary order.
    # Strategy: 
    # 1. Process all "images" (jpg). Save cropped.
    # 2. Process all "masks" (png). Need to know how the corresponding image was cropped?
    #    OR just apply the same logic?
    #    Strictly speaking, finding the contour on the mask might differ if the mask is small (tumor only).
    #    We MUST use the image's contour to crop the mask.
    
    # Let's verify structure.
    # segmentation_task/train/images/*.jpg
    # segmentation_task/train/masks/*.png
    
    # So we should iterate specifically.
    
    # -- Step 1: Clone Directory Structure --
    print("[INFO] Cloning directory structure...")
    for dir_path in [x for x in files if x.is_dir()]:
        rel_path = dir_path.relative_to(DATA_ROOT)
        (OUTPUT_ROOT / rel_path).mkdir(parents=True, exist_ok=True)
    
    # Also create root if empty
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
        
    # -- Step 2: Process Classification Task (Images only) --
    print("[INFO] Processing Classification Task...")
    cls_images = list((DATA_ROOT / 'classification_task').rglob('*.jpg'))
    for img_path in tqdm(cls_images, desc="Classification"):
        rel_path = img_path.relative_to(DATA_ROOT)
        out_path = OUTPUT_ROOT / rel_path
        
        # Read
        img = cv2.imread(str(img_path))
        if img is None: continue
        
        # Process
        processed_img, _, success = skull_strip_and_crop(img)
        
        # Save
        if success:
            cv2.imwrite(str(out_path), processed_img)
        else:
            # If failed (no contour), copy original or skip? 
            # Better copy to keep dataset size, but maybe warn
            shutil.copy2(img_path, out_path)

    # -- Step 3: Process Segmentation Task (Image + Mask Pair) --
    print("[INFO] Processing Segmentation Task...")
    # Iterate images in segmentation task (train and test)
    for split in ['train', 'test']:
        print(f"  Processing split: {split}")
        seg_images_dir = DATA_ROOT / 'segmentation_task' / split / 'images'
        seg_masks_dir = DATA_ROOT / 'segmentation_task' / split / 'masks'
        
        if not seg_images_dir.exists():
            print(f"  [WARN] Split {split} not found, skipping.")
            continue
            
        seg_images = list(seg_images_dir.glob('*.jpg'))
    
    for img_path in tqdm(seg_images, desc="Segmentation"):
        # Paths
        mask_name = img_path.stem + ".png"
        mask_path = seg_masks_dir / mask_name
        
        rel_img_path = img_path.relative_to(DATA_ROOT)
        out_img_path = OUTPUT_ROOT / rel_img_path
        
        if split == 'train':
             rel_mask_path = Path(f'segmentation_task/{split}/masks') / mask_name
        else:
             rel_mask_path = Path(f'segmentation_task/{split}/masks') / mask_name
             
        # Actually just generic:
        rel_mask_path = Path(f'segmentation_task/{split}/masks') / mask_name
        out_mask_path = OUTPUT_ROOT / rel_mask_path
        
        # Make sure parent dirs exist (cloned above, but safety check)
        out_img_path.parent.mkdir(parents=True, exist_ok=True)
        out_mask_path.parent.mkdir(parents=True, exist_ok=True)

        # Load
        img = cv2.imread(str(img_path))
        
        mask = None
        if mask_path.exists():
            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            
        # Process
        # Note: If mask exists, skull_strip_and_crop applies the same crop to it
        processed_img, processed_mask, success = skull_strip_and_crop(img, mask)
        
        if success:
            cv2.imwrite(str(out_img_path), processed_img)
            if processed_mask is not None:
                cv2.imwrite(str(out_mask_path), processed_mask)
        else:
            shutil.copy2(img_path, out_img_path)
            if mask_path.exists():
                shutil.copy2(mask_path, out_mask_path)
                
    # -- Step 4: Copy non-image files (yaml, txt, etc) --
    print("[INFO] Copying metadata files...")
    others = [f for f in files if f.suffix.lower() not in image_extensions and f.is_file()]
    for other_path in others:
        rel_path = other_path.relative_to(DATA_ROOT)
        out_path = OUTPUT_ROOT / rel_path
        if not out_path.exists(): # Don't overwrite if we generated it (unlikely)
            shutil.copy2(other_path, out_path)
            
    print("[INFO] Preprocessing Complete.")

if __name__ == "__main__":
    process_dataset()
