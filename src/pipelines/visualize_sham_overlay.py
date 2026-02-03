"""
Script to visualize SHAM heatmaps overlaid on BRISC2025 MRI images and Masks.
Investigates low IoU scores by comparing heatmaps directly with Ground Truth.
"""

import sys
import os
import cv2
import yaml
import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm import tqdm
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as transforms

project_root = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(project_root))

from src.core.model import load_model
from src.core.sham import get_target_layer_for_model, calculate_raw_heatmaps, calculate_sham, create_sham_explainer
from src.utils.visualization import save_composite_visualization, denormalize_image

# Dataset Configuration
DATASET_CONFIG_PATH = project_root / 'configs/datasets/brisc2025.yaml'
MODEL_NAME = 'convnext_base'
WEIGHTS_PATH = project_root / 'weights/convnext_base/brisc2025_stripped_best.pth' 

class BriscVizDataset(Dataset):
    """
    Dataset wrapper to return image paths for mask matching.
    """
    def __init__(self, root_dir, class_mapping, transform=None, split='val'):
        self.root_dir = Path(root_dir)
        self.transform = transform
        self.split = split
        
        # Determine image directory (classification task structure)
        # However, for visualization, we might want to iterate *segmentation* images 
        # or classification images and find matching masks.
        # Let's inspect all classification images that are in the validation split.
        # Since we don't have the exact split indices file, we'll just take a random subset or first N.
        # Actually, let's use the segmentation folder as source to ENSURE masks exist.
        
        self.images_dir = self.root_dir / 'segmentation_task' / 'test' / 'images'
        self.masks_dir = self.root_dir / 'segmentation_task' / 'test' / 'masks'
        
        valid_extensions = {'.jpg', '.jpeg', '.png'}
        
        # Load all images in segmentation task
        self.samples = []
        for img_path in sorted(self.images_dir.glob('*')):
            if img_path.suffix.lower() in valid_extensions:
                mask_name = img_path.stem + ".png"
                mask_path = self.masks_dir / mask_name
                
                label = -1
                if '_gl_' in img_path.name: label = 0
                elif '_me_' in img_path.name: label = 1
                elif '_pi_' in img_path.name: label = 2
                elif '_no_' in img_path.name: label = 3
                
                if label != -1 and mask_path.exists():
                    self.samples.append((str(img_path), str(mask_path), label))
                    
        print(f"[INFO] Found {len(self.samples)} samples with matching masks.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, mask_path, label = self.samples[idx]
        
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask.shape != image.shape[:2]:
            mask = cv2.resize(mask, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
        
        if self.transform:
            image_tensor = self.transform(image)
        else:
            image_tensor = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
            
        return image_tensor, label, mask, img_path

def compute_iou(heatmap, mask, threshold=0.1):
    """
    Compute IoU between heatmap (binarized) and mask.
    """
    # Binarize heatmap
    intersection = np.logical_and(heatmap > threshold, mask > 0)
    union = np.logical_or(heatmap > threshold, mask > 0)
    
    if np.sum(union) == 0:
        return 0.0
    
    return np.sum(intersection) / np.sum(union)

def main():
    print("="*50)
    print("SHAM Visualization Debug Script")
    print("="*50)
    
    # 1. Config & Setup
    with open(DATASET_CONFIG_PATH, 'r') as f:
        config = yaml.safe_load(f)
        
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    output_dir = project_root / 'results/brisc2025/visualization_debug'
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 2. Load Model
    weights_path = WEIGHTS_PATH
    if not weights_path.exists():
        checkpoints_dir = project_root / 'results/brisc2025/checkpoints'
        if checkpoints_dir.exists():
            pth_files = list(checkpoints_dir.glob('*.pth'))
            if pth_files:
                weights_path = pth_files[0]
                print(f"[WARN] Preferred weights not found. Using: {weights_path}")
    
    if not weights_path.exists():
        print(f"[ERROR] No weights found at {WEIGHTS_PATH} or in checkpoints dir.")
    
    print(f"[INFO] Loading model {MODEL_NAME}...")
    model = load_model(
        model_name=MODEL_NAME, 
        num_classes=4, 
        weights_path=str(weights_path) if weights_path.exists() else None,
        device=str(device)
    )
    target_layer = get_target_layer_for_model(model, MODEL_NAME)
    
    # 3. Dataset
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=config['normalization']['mean'],
            std=config['normalization']['std']
        )
    ])
    
    dataset = BriscVizDataset(
        root_dir=project_root / 'datasets/brisc2025',
        class_mapping=config['class_mapping'],
        transform=transform
    )
    
    # Subset for visualization (take random 20)
    all_indices = np.arange(len(dataset))
    np.random.seed(42) # For reproducibility
    np.random.shuffle(all_indices)
    subset_indices = all_indices[:20]
    subset_dataset = torch.utils.data.Subset(dataset, subset_indices)
    dataloader = DataLoader(subset_dataset, batch_size=1, shuffle=False)
    
    # 4. Initialize SHAM explainer
    print("[INFO] Initializing SHAP background...")
    background_batch = []
    # Pick 10 random images for background (from the full dataset to represent distribution)
    indices = np.random.choice(len(dataset), 10, replace=False)
    for idx in indices:
        img, _, _, _ = dataset[idx]
        background_batch.append(img)
    background_tensor = torch.stack(background_batch).to(device)
    
    explainer = create_sham_explainer(model, background_tensor, device)
    
    # 5. Visualization Loop
    print(f"[INFO] Starting visualization of {len(subset_indices)} samples...")
    
    results = []
    alpha = 0.70 # Optimized Alpha
    
    for i, (image_tensor, label, mask, img_path_str) in enumerate(tqdm(dataloader)):
        
        image_tensor = image_tensor.to(device)
        label = label.item()
        img_path = Path(img_path_str[0])
        mask_np = mask.squeeze().numpy()
        
        # Resize mask to 224x224 for evaluation
        mask_resized = cv2.resize(mask_np, (224, 224), interpolation=cv2.INTER_NEAREST)
        mask_resized = (mask_resized > 0).astype(np.float32) # Binary 0/1
        
        # Model Prediction
        outputs = model(image_tensor)
        idx_pred = outputs.argmax().item()
        
        # Get Heatmaps
        heatmap_gc, heatmap_shap = calculate_raw_heatmaps(
            model, explainer, image_tensor, idx_pred, target_layer, device
        )
        
        # Compute SHAM
        heatmap_sham = calculate_sham(
            heatmap_gc, heatmap_shap, alpha=alpha, gamma=0.9
        )
        
        # Compute IoU
        # Normalize heatmaps for IoU calculation
        h_gc_norm = (heatmap_gc - heatmap_gc.min()) / (heatmap_gc.max() - heatmap_gc.min() + 1e-8)
        h_shap_norm = (heatmap_shap - heatmap_shap.min()) / (heatmap_shap.max() - heatmap_shap.min() + 1e-8)
        h_sham_norm = (heatmap_sham - heatmap_sham.min()) / (heatmap_sham.max() - heatmap_sham.min() + 1e-8)
        
        iou_gc = compute_iou(h_gc_norm, mask_resized)
        iou_shap = compute_iou(h_shap_norm, mask_resized)
        iou_sham = compute_iou(h_sham_norm, mask_resized)
        
        results.append({
            'filename': img_path.name,
            'label': label,
            'pred': idx_pred,
            'iou_gradcam': iou_gc,
            'iou_shap': iou_shap,
            'iou_sham': iou_sham
        })
        
        # Visualization
        original_img = denormalize_image(image_tensor.cpu())
        
        # Mask overlay (Green)
        mask_rgb = np.zeros_like(original_img)
        mask_rgb[:, :, 1] = mask_resized  # Green channel
        
        output_filename = output_dir / f"{i:03d}_{img_path.stem}_L{label}P{idx_pred}.png"
        
        save_composite_visualization(
            original_image=original_img,
            gradcam_heatmap=heatmap_gc,
            shap_heatmap=heatmap_shap,
            sham_heatmap=heatmap_sham,
            output_path=str(output_filename),
            ground_truth_mask=mask_resized,
            overlay_image=mask_rgb, # Pass mask as overlay
            iou_scores={'gradcam': iou_gc, 'shap': iou_shap, 'sham': iou_sham}
        )
        
    # Summary
    mean_iou_sham = np.mean([r['iou_sham'] for r in results])
    print(f"\n[RESULT] Mean IoU (SHAM): {mean_iou_sham:.4f}")
    print(f"[RESULT] Mean IoU (GradCAM): {np.mean([r['iou_gradcam'] for r in results]):.4f}")
    print(f"[RESULT] Mean IoU (SHAP): {np.mean([r['iou_shap'] for r in results]):.4f}")
    print(f"[INFO] Visualizations saved to: {output_dir}")

if __name__ == "__main__":
    main()
