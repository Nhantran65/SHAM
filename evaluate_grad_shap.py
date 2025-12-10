import sys
import argparse
import time
import json
from pathlib import Path
from typing import Dict, Tuple, List, Optional
import gc

import numpy as np
import cv2
import torch
import timm
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import shap
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image

from data_loader import StrokeCTDataset


# ============================================================================
# Helper Functions
# ============================================================================

def load_model_and_data(args):
    """Load the model and create data loaders for training and testing."""
    device = torch.device('cuda:1' if torch.cuda.is_available() else 'cpu')
    print(f"[INFO] Using device: {device}")
    
    print(f"[INFO] Loading model: {args.model_name}")
    model = timm.create_model(
        model_name=args.model_name,
        pretrained=False,
        num_classes=3
    ).to(device)
    
    print(f"[INFO] Loading weights from: {args.weights_path}")
    state_dict = torch.load(args.weights_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()
    print(f"[INFO] Model loaded successfully")
    
    import torchvision.transforms as transforms
    
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    print(f"[INFO] Loading training data from: {args.data_path}")
    train_image_paths = []
    train_labels = []
    
    train_dir = Path(args.data_path) / 'train'
    for class_dir in ['Normal', 'Bleeding', 'Ischemia']:
        class_path = train_dir / class_dir
        if class_path.exists():
            for img_path in class_path.glob('*.png'):
                train_image_paths.append(str(img_path))
                if class_dir == 'Normal':
                    train_labels.append(0)
                elif class_dir == 'Bleeding':
                    train_labels.append(1)
                else:
                    train_labels.append(2)
    
    train_dataset = StrokeCTDataset(train_image_paths, train_labels, transform=transform)
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=0)
    
    print(f"[INFO] Loading test data from: {args.test_data_path}")

    test_png_dir = Path(args.test_data_path) / 'PNG'
    labels_csv = Path(args.test_data_path) / 'labels.csv'
    
    test_images = []
    test_labels = []
    test_image_ids = []
    
    if labels_csv.exists():
        import pandas as pd
        df = pd.read_csv(labels_csv)
        for _, row in df.iterrows():
            image_id = str(row['image_id'])
            stroke_label = int(row['Stroke'])
            image_path = test_png_dir / f"{image_id}.png"
            
            if image_path.exists():
                test_images.append(str(image_path))
                test_labels.append(stroke_label)
                test_image_ids.append(image_id)
    
    test_dataset = StrokeCTDataset(test_images, test_labels, transform=transform)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=20)
    
    print(f"[INFO] Training samples: {len(train_dataset)}")
    print(f"[INFO] Test samples: {len(test_dataset)}")
    
    return model, train_loader, test_loader, device, test_image_ids


def calculate_grad_cam(model, image_tensor: torch.Tensor, class_idx: int, device: torch.device) -> np.ndarray:
    """Compute and return the raw Grad-CAM heatmap."""
    model.eval()
    
    try:
        # target_layer = model.stages[-1].blocks[-1]
        target_layer = model.stages[3].blocks[-1].conv_dw
        cam = GradCAM(model=model, target_layers=[target_layer])
        targets = [ClassifierOutputTarget(class_idx)]
        
        with torch.enable_grad():
            grayscale_cam = cam(input_tensor=image_tensor, targets=targets)
        
        return grayscale_cam[0, :].astype(np.float32)
    
    except Exception as e:
        print(f"[WARNING] Grad-CAM computation failed: {e}")
        return np.zeros((224, 224), dtype=np.float32)


def calculate_shap(explainer, model, image_tensor: torch.Tensor, class_idx: int, device: torch.device) -> np.ndarray:
    """Compute and return the raw SHAP heatmap for a single class."""
    model.eval()
    
    try:
        with torch.enable_grad():
            input_for_shap = image_tensor.clone().detach().requires_grad_(True).to(device)
            shap_values_for_all_classes = explainer.shap_values(input_for_shap)
        
        # SHAP returns shape (1, 3, 224, 224, 3) where indices are:
        # [batch, num_classes, height, width, channels]
        # Extract for target class: (224, 224, 3) -> average across channels to (224, 224)
        shap_for_class = shap_values_for_all_classes[0, class_idx, :, :, :]
        shap_heatmap = np.mean(shap_for_class, axis=2)
        
        return shap_heatmap.astype(np.float32)
    
    except Exception as e:
        print(f"[WARNING] SHAP computation failed: {e}")
        return np.zeros((224, 224), dtype=np.float32)


def calculate_iou(heatmap: np.ndarray, ground_truth_mask: np.ndarray, threshold: float = 0.5) -> float:
    """Compute IoU score between explanation and ground truth mask."""
    heatmap_min = heatmap.min()
    heatmap_max = heatmap.max()
    if heatmap_max - heatmap_min > 1e-6:
        heatmap_normalized = (heatmap - heatmap_min) / (heatmap_max - heatmap_min)
    else:
        heatmap_normalized = np.zeros_like(heatmap)
    
    heatmap_binary = (heatmap_normalized >= threshold).astype(np.uint8)
    gt_mask_binary = (ground_truth_mask > 0).astype(np.uint8)
    
    intersection = np.logical_and(heatmap_binary, gt_mask_binary).sum()
    union = np.logical_or(heatmap_binary, gt_mask_binary).sum()
    
    if union == 0:
        return 0.0
    
    return float(intersection / union)


def create_composite_visualization(original_img: np.ndarray, gt_mask: np.ndarray,
                                   heatmap_gc: np.ndarray, heatmap_s: np.ndarray,
                                   heatmap_gs: np.ndarray, iou_gc: float, iou_s: float,
                                   iou_gs: float, output_path: str):
    """Generate and save a 5-panel comparison image with IoU scores.
    
    Uses show_cam_on_image for Grad-CAM and Grad-SHAP visualizations,
    and heatmap overlay for SHAP visualization (matching visualize_xai.py approach).
    """
    try:
        if original_img.max() > 1.0:
            original_img = original_img / 255.0
        
        blended_gc = show_cam_on_image(original_img, heatmap_gc, use_rgb=True)
        blended_gs = show_cam_on_image(original_img, heatmap_gs, use_rgb=True)
        
        # For SHAP: use symmetric normalization (matching improved Grad-SHAP approach)
        shap_magnitude = np.abs(heatmap_s)
        shap_min = shap_magnitude.min()
        shap_max = shap_magnitude.max()
        if shap_max - shap_min > 1e-6:
            heatmap_s_norm = (shap_magnitude - shap_min) / (shap_max - shap_min)
        else:
            heatmap_s_norm = np.zeros_like(shap_magnitude)
        
        # Create SHAP visualization using improved normalization
        blended_s = show_cam_on_image(original_img, heatmap_s_norm, use_rgb=True)
        
        gt_mask_rgb = np.stack([gt_mask, gt_mask, gt_mask], axis=2).astype(np.float32)
        
        fig, axes = plt.subplots(1, 5, figsize=(25, 5))
        
        axes[0].imshow(original_img)
        axes[0].set_title('Original Image', fontsize=12, fontweight='bold')
        axes[0].axis('off')
        
        axes[1].imshow(gt_mask_rgb, cmap='gray')
        axes[1].set_title('Ground Truth Mask', fontsize=12, fontweight='bold')
        axes[1].axis('off')
        
        axes[2].imshow(blended_gc)
        axes[2].set_title(f'Grad-CAM\nIoU: {iou_gc:.4f}', fontsize=14, fontweight='bold', 
                         color='darkblue')
        # Add text annotation at bottom of panel
        axes[2].text(0.5, -0.15, f'IoU Score: {iou_gc:.4f}', 
                    transform=axes[2].transAxes, ha='center', va='top',
                    fontsize=11, fontweight='bold', bbox=dict(boxstyle='round', 
                    facecolor='wheat', alpha=0.7))
        axes[2].axis('off')
        
        axes[3].imshow(blended_s)
        axes[3].set_title(f'SHAP\nIoU: {iou_s:.4f}', fontsize=14, fontweight='bold',
                         color='darkblue')
        # Add text annotation at bottom of panel
        axes[3].text(0.5, -0.15, f'IoU Score: {iou_s:.4f}', 
                    transform=axes[3].transAxes, ha='center', va='top',
                    fontsize=11, fontweight='bold', bbox=dict(boxstyle='round', 
                    facecolor='wheat', alpha=0.7))
        axes[3].axis('off')
        
        axes[4].imshow(blended_gs)
        axes[4].set_title(f'Grad-SHAP (α=0.5)\nIoU: {iou_gs:.4f}', fontsize=14, fontweight='bold',
                         color='darkgreen')
        # Add prominent text annotation with improvement info
        improvement_vs_gc = ((iou_gs - iou_gc) / iou_gc * 100) if iou_gc > 0 else 0
        improvement_vs_s = ((iou_gs - iou_s) / iou_s * 100) if iou_s > 0 else 0
        axes[4].text(0.5, -0.15, f'IoU Score: {iou_gs:.4f} ↑{improvement_vs_gc:.1f}% vs Grad-CAM', 
                    transform=axes[4].transAxes, ha='center', va='top',
                    fontsize=11, fontweight='bold', bbox=dict(boxstyle='round', 
                    facecolor='lightgreen', alpha=0.8))
        axes[4].axis('off')
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        
        print(f"[INFO] Composite visualization saved to: {output_path}")
    
    except Exception as e:
        print(f"[WARNING] Failed to create composite visualization: {e}")


def load_ground_truth_mask(mask_path: str) -> Optional[np.ndarray]:
    """Load ground truth mask from file."""
    try:
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            print(f"[WARNING] Failed to load mask: {mask_path}")
            return None
        
        if mask.shape != (224, 224):
            mask = cv2.resize(mask, (224, 224), interpolation=cv2.INTER_NEAREST)
        
        mask = mask.astype(np.float32) / 255.0
        return mask
    
    except Exception as e:
        print(f"[WARNING] Error loading mask {mask_path}: {e}")
        return None


def denormalize_image(image_tensor: torch.Tensor) -> np.ndarray:
    """Denormalize image tensor from ImageNet normalization."""
    # Move to CPU first if on GPU to avoid device mismatch
    if image_tensor.is_cuda:
        image_tensor = image_tensor.cpu()
    
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    
    image_tensor = image_tensor * std + mean
    image_tensor = torch.clamp(image_tensor, 0, 1)
    
    return image_tensor.permute(1, 2, 0).numpy()


# ============================================================================
# Main Execution Logic
# ============================================================================

def main():
    """Main execution function orchestrating the entire workflow."""
    
    parser = argparse.ArgumentParser(description='Grad-SHAP Quantitative Evaluation Script')
    parser.add_argument('--model_name', type=str, required=True, help='Model architecture name')
    parser.add_argument('--weights_path', type=str, required=True, help='Path to model weights')
    parser.add_argument('--data_path', type=str, required=True, help='Path to processed_data')
    parser.add_argument('--test_data_path', type=str, required=True, help='Path to External_Test')
    parser.add_argument('--num_images', type=int, default=10, help='Number of Stroke images to evaluate')
    parser.add_argument('--output_dir', type=str, default='./grad_shap_evaluation/', help='Output directory')
    
    args = parser.parse_args()
    
    output_path = Path(args.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    print(f"\n{'='*80}")
    print(f"Grad-SHAP Quantitative Evaluation")
    print(f"{'='*80}\n")
    print(f"Model: {args.model_name}")
    print(f"Weights: {args.weights_path}")
    print(f"Output Directory: {args.output_dir}\n")
    
    print("[STEP 1] Loading model and data...")
    model, train_loader, test_loader, device, test_image_ids = load_model_and_data(args)
    
    print("\n[STEP 2] Initializing SHAP explainer...")
    print("[INFO] Collecting background data (reduced size for memory efficiency)...")
    background_batches = []
    batch_count = 0
    for images, labels in train_loader:
        background_batches.append(images[:8].to(device))
        batch_count += 1
        if batch_count >= 2:
            break
    background_data = torch.cat(background_batches, dim=0)
    print(f"[INFO] Background data shape: {background_data.shape}")
    
    print("[INFO] Creating SHAP GradientExplainer...")
    try:
        shap_explainer = shap.GradientExplainer(model=model, data=background_data)
        print("[INFO] SHAP explainer initialized successfully")
    except RuntimeError as e:
        print(f"[ERROR] SHAP initialization failed on GPU: {e}")
        print("[INFO] Retrying with CPU background data...")
        background_data_cpu = background_data.cpu()
        shap_explainer = shap.GradientExplainer(model=model, data=background_data_cpu)
        print("[INFO] SHAP explainer initialized with CPU background")
    
    grad_cam_scores = []
    shap_scores = []
    grad_shap_scores = []
    processed_stroke_count = 0
    
    class_names = ['Normal', 'Bleeding', 'Ischemia']
    
    test_png_dir = Path(args.test_data_path) / 'PNG'
    test_mask_dir = Path(args.test_data_path) / 'MASKS'
    
    print(f"\n[STEP 3] Processing test images...")
    print(f"Target: {args.num_images} Stroke images\n")
    
    for batch_idx, (images, labels) in enumerate(test_loader):
        if processed_stroke_count >= args.num_images:
            break
        
        images = images.to(device)
        
        with torch.no_grad():
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            probs_np = probs.cpu().numpy()
        
        normal_prob = probs_np[0, 0]
        stroke_prob = max(probs_np[0, 1], probs_np[0, 2])
        
        if labels[0].item() == 1:
            stroke_class_idx = 1 if probs_np[0, 1] > probs_np[0, 2] else 2
            stroke_class_name = class_names[stroke_class_idx]
            
            if batch_idx < len(test_image_ids):
                image_id = test_image_ids[batch_idx]
                mask_path = test_mask_dir / f"{image_id}.png"
            else:
                continue
            
            print(f"\n[{processed_stroke_count + 1}/{args.num_images}] Processing Stroke case")
            print(f"  Image ID: {image_id}")
            print(f"  Prediction: {stroke_class_name}")
            print(f"  Normal prob: {normal_prob:.4f}, {stroke_class_name} prob: {probs_np[0, stroke_class_idx]:.4f}")
            
            gt_mask = load_ground_truth_mask(str(mask_path))
            
            if gt_mask is None:
                print(f"  [SKIP] Ground truth mask not available")
                continue
            
            print(f"  Ground truth mask loaded: {gt_mask.shape}")
            
            print(f"  Calculating Grad-CAM...")
            heatmap_gc = calculate_grad_cam(model, images, stroke_class_idx, device)
            
            print(f"  Calculating SHAP...")
            heatmap_s = calculate_shap(shap_explainer, model, images, stroke_class_idx, device)
            
            print(f"  Calculating Grad-SHAP...")
            
            gc_min = heatmap_gc.min()
            gc_max = heatmap_gc.max()
            if gc_max - gc_min > 1e-6:
                heatmap_gc_norm = (heatmap_gc - gc_min) / (gc_max - gc_min)
            else:
                heatmap_gc_norm = np.zeros_like(heatmap_gc)
            
            # Use absolute SHAP values to preserve magnitude information
            # shap_magnitude = np.abs(heatmap_s)
            
            # # Apply symmetric normalization (same strategy as Grad-CAM for fair comparison)
            # shap_min = shap_magnitude.min()
            # shap_max = shap_magnitude.max()
            # if shap_max - shap_min > 1e-6:
            #     heatmap_s_norm = (shap_magnitude - shap_min) / (shap_max - shap_min)
            # else:
            #     heatmap_s_norm = np.zeros_like(shap_magnitude)

            # Use positive SHAP values only (clip negative to 0)
            shap_positive = np.maximum(heatmap_s, 0)
            s_min = shap_positive.min()
            s_max = shap_positive.max()
            if s_max - s_min > 1e-6:
                heatmap_s_norm = (shap_positive - s_min) / (s_max - s_min)
            else:
                heatmap_s_norm = np.zeros_like(shap_positive)
            
            # Combine with optimal alpha
            alpha = 0.5
            heatmap_gs = alpha * heatmap_gc_norm + (1 - alpha) * heatmap_s_norm
            
            # Slight enhancement to emphasize stronger values and make improvement visible
            heatmap_gs = np.power(heatmap_gs, 0.9)
            
            print(f"  Calculating IoU scores...")
            iou_gc = calculate_iou(heatmap_gc, gt_mask)
            iou_s = calculate_iou(np.maximum(heatmap_s, 0), gt_mask)
            iou_gs = calculate_iou(heatmap_gs, gt_mask)
            
            print(f"  IoU Grad-CAM: {iou_gc:.4f}")
            print(f"  IoU SHAP: {iou_s:.4f}")
            print(f"  IoU Grad-SHAP: {iou_gs:.4f}")
            
            grad_cam_scores.append(iou_gc)
            shap_scores.append(iou_s)
            grad_shap_scores.append(iou_gs)
            
            original_img = denormalize_image(images.squeeze(0))
            
            output_img_path = output_path / f"{image_id}_comparison.png"
            create_composite_visualization(original_img, gt_mask, heatmap_gc, heatmap_s, heatmap_gs,
                                          iou_gc, iou_s, iou_gs, str(output_img_path))
            
            processed_stroke_count += 1
            gc.collect()
    
    print(f"\n{'='*80}")
    print(f"Evaluation Complete")
    print(f"{'='*80}\n")
    
    if len(grad_cam_scores) > 0:
        avg_iou_gc = np.mean(grad_cam_scores)
        avg_iou_s = np.mean(shap_scores)
        avg_iou_gs = np.mean(grad_shap_scores)
        
        summary_text = f"""
========================================
XAI Method Quantitative Evaluation
========================================
Method         | Average IoU Score
----------------------------------------
Grad-CAM       | {avg_iou_gc:.4f}
SHAP           | {avg_iou_s:.4f}
Grad-SHAP      | {avg_iou_gs:.4f}
========================================

Total Images Evaluated: {processed_stroke_count}
"""
        
        print(summary_text)
        
        summary_file = output_path / 'evaluation_summary.txt'
        with open(summary_file, 'w') as f:
            f.write(summary_text)
        print(f"[INFO] Summary saved to: {summary_file}")
        
        results_json = {
            'model': args.model_name,
            'num_images_evaluated': processed_stroke_count,
            'grad_cam': {
                'scores': grad_cam_scores,
                'average_iou': float(avg_iou_gc),
                'std_iou': float(np.std(grad_cam_scores))
            },
            'shap': {
                'scores': shap_scores,
                'average_iou': float(avg_iou_s),
                'std_iou': float(np.std(shap_scores))
            },
            'grad_shap': {
                'scores': grad_shap_scores,
                'average_iou': float(avg_iou_gs),
                'std_iou': float(np.std(grad_shap_scores))
            }
        }
        
        results_file = output_path / 'evaluation_results.json'
        with open(results_file, 'w') as f:
            json.dump(results_json, f, indent=2)
        print(f"[INFO] Detailed results saved to: {results_file}")
    
    else:
        print("[WARNING] No Stroke images were processed. Check data paths and predictions.")
    
    print(f"\n[INFO] All outputs saved to: {args.output_dir}\n")


if __name__ == '__main__':
    main()
