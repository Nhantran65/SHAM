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
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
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
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=20)
    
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


def calculate_raw_heatmaps(model, explainer, image_tensor: torch.Tensor, class_idx: int, device: torch.device) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute both Grad-CAM and SHAP heatmaps in a single call.
    
    Args:
        model: The model to explain
        explainer: Pre-initialized SHAP explainer
        image_tensor: Input image tensor of shape (1, 3, 224, 224)
        class_idx: Target class index
        device: Device to run on
        
    Returns:
        Tuple of (grad_cam_heatmap, shap_heatmap) both as (224, 224) numpy arrays
    """
    model.eval()
    
    try:
        # Calculate Grad-CAM
        target_layer = model.stages[-1].blocks[-1]
        cam = GradCAM(model=model, target_layers=[target_layer])
        targets = [ClassifierOutputTarget(class_idx)]
        
        with torch.enable_grad():
            grayscale_cam = cam(input_tensor=image_tensor, targets=targets)
        
        heatmap_gc = grayscale_cam[0, :].astype(np.float32)
        
    except Exception as e:
        print(f"[WARNING] Grad-CAM computation failed: {e}")
        heatmap_gc = np.zeros((224, 224), dtype=np.float32)
    
    try:
        # Calculate SHAP
        with torch.enable_grad():
            input_for_shap = image_tensor.clone().detach().requires_grad_(True).to(device)
            shap_values = explainer.shap_values(input_for_shap)
        
        # Extract for target class and average across channels
        shap_for_class = shap_values[0, class_idx, :, :, :]
        heatmap_s = np.mean(shap_for_class, axis=2)
        
    except Exception as e:
        print(f"[WARNING] SHAP computation failed: {e}")
        heatmap_s = np.zeros((224, 224), dtype=np.float32)
    
    return heatmap_gc, heatmap_s


def normalize_and_combine(heatmap_gc: np.ndarray, heatmap_s: np.ndarray, alpha: float) -> np.ndarray:
    """
    Combine Grad-CAM and SHAP heatmaps using weighted addition with parameter alpha.
    
    Args:
        heatmap_gc: Grad-CAM heatmap (224, 224)
        heatmap_s: SHAP heatmap (224, 224)
        alpha: Mixing parameter (0 to 1)
               alpha=1.0: Pure Grad-CAM
               alpha=0.0: Pure SHAP
               alpha=0.5: Equal mix
        
    Returns:
        Combined heatmap (224, 224)
    """
    # Normalize Grad-CAM to [0, 1]
    gc_min = heatmap_gc.min()
    gc_max = heatmap_gc.max()
    if gc_max - gc_min > 1e-6:
        heatmap_gc_norm = (heatmap_gc - gc_min) / (gc_max - gc_min)
    else:
        heatmap_gc_norm = np.zeros_like(heatmap_gc)
    
    # Extract positive SHAP values and normalize
    shap_positive = np.maximum(heatmap_s, 0)  # Keep only positive values
    shap_max = shap_positive.max()
    if shap_max > 1e-6:
        heatmap_s_norm = shap_positive / shap_max
    else:
        heatmap_s_norm = np.zeros_like(shap_positive)
    
    # Weighted combination: alpha * Grad-CAM + (1-alpha) * SHAP
    combined_heatmap = alpha * heatmap_gc_norm + (1 - alpha) * heatmap_s_norm
    combined_heatmap = np.power(combined_heatmap, 0.9)
    
    # Apply 10% Denoising
    threshold = 0.1 * combined_heatmap.max()
    combined_heatmap[combined_heatmap < threshold] = 0
    
    return combined_heatmap.astype(np.float32)


def calculate_iou(heatmap: np.ndarray, ground_truth_mask: np.ndarray, threshold: float = 0.5) -> float:
    """
    Compute IoU score between explanation heatmap and ground truth mask.
    
    Args:
        heatmap: Explanation heatmap (224, 224)
        ground_truth_mask: Binary ground truth mask (224, 224)
        threshold: Threshold to binarize the heatmap (default: 0.5)
        
    Returns:
        IoU score (float between 0 and 1)
    """
    # Normalize heatmap to [0, 1]
    heatmap_min = heatmap.min()
    heatmap_max = heatmap.max()
    if heatmap_max - heatmap_min > 1e-6:
        heatmap_normalized = (heatmap - heatmap_min) / (heatmap_max - heatmap_min)
    else:
        heatmap_normalized = np.zeros_like(heatmap)
    
    # Binarize at threshold
    heatmap_binary = (heatmap_normalized >= threshold).astype(np.uint8)
    
    # Ensure ground truth mask is binary
    gt_mask_binary = (ground_truth_mask > 0).astype(np.uint8)
    
    # Calculate IoU
    intersection = np.logical_and(heatmap_binary, gt_mask_binary).sum()
    union = np.logical_or(heatmap_binary, gt_mask_binary).sum()
    
    if union == 0:
        return 0.0
    
    return float(intersection / union)


def load_ground_truth_mask(mask_path: str) -> Optional[np.ndarray]:
    """Load ground truth mask from file."""
    try:
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            return None
        
        if mask.shape != (224, 224):
            mask = cv2.resize(mask, (224, 224), interpolation=cv2.INTER_NEAREST)
        
        mask = mask.astype(np.float32) / 255.0
        return mask
    
    except Exception as e:
        print(f"[WARNING] Error loading mask {mask_path}: {e}")
        return None


# ============================================================================
# Main Optimization Logic
# ============================================================================

def main():
    """Main execution function orchestrating the optimization."""
    
    parser = argparse.ArgumentParser(description='Grad-SHAP Alpha Optimization Script')
    parser.add_argument('--model_name', type=str, required=True, help='Model architecture name')
    parser.add_argument('--weights_path', type=str, required=True, help='Path to model weights')
    parser.add_argument('--data_path', type=str, required=True, help='Path to processed_data')
    parser.add_argument('--test_data_path', type=str, required=True, help='Path to External_Test')
    parser.add_argument('--num_images', type=int, default=10, help='Number of Stroke images to evaluate')
    parser.add_argument('--output_dir', type=str, default='./grad_shap_optimization/', help='Output directory')
    parser.add_argument('--num_alphas', type=int, default=11, help='Number of alpha values to test (0 to 1)')
    
    args = parser.parse_args()
    
    output_path = Path(args.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    print(f"\n{'='*80}")
    print(f"Grad-SHAP Alpha Optimization")
    print(f"{'='*80}\n")
    print(f"Model: {args.model_name}")
    print(f"Weights: {args.weights_path}")
    print(f"Output Directory: {args.output_dir}\n")
    
    # ========================================================================
    # Step 1: Initialization
    # ========================================================================
    
    print("[STEP 1] Loading model and data...")
    model, train_loader, test_loader, device, test_image_ids = load_model_and_data(args)
    
    print("\n[STEP 2] Initializing SHAP explainer...")
    print("[INFO] Collecting background data...")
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
    
    # Define alpha range
    alphas_to_test = np.linspace(0, 1, args.num_alphas)
    print(f"\n[INFO] Testing alpha values: {alphas_to_test}")
    
    # Create results dictionary
    results = {float(alpha): [] for alpha in alphas_to_test}
    
    # Class mappings
    class_names = ['Normal', 'Bleeding', 'Ischemia']
    
    # Get test image paths
    test_png_dir = Path(args.test_data_path) / 'PNG'
    test_mask_dir = Path(args.test_data_path) / 'MASKS'
    
    print(f"\n[STEP 3] Processing test images...")
    print(f"Target: {args.num_images} Stroke images\n")
    
    # ========================================================================
    # Step 2: Main Processing Loop (Outer Loop over Images)
    # ========================================================================
    
    processed_stroke_count = 0
    
    for batch_idx, (images, labels) in enumerate(test_loader):
        if processed_stroke_count >= args.num_images:
            break
        
        images = images.to(device)
        
        # Get model prediction
        with torch.no_grad():
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            probs_np = probs.cpu().numpy()
        
        # Convert to binary (Stroke vs No Stroke)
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
            
            # Load ground truth mask
            gt_mask = load_ground_truth_mask(str(mask_path))
            
            if gt_mask is None:
                print(f"  [SKIP] Ground truth mask not available")
                continue
            
            print(f"  Ground truth mask loaded: {gt_mask.shape}")
            
            # Calculate raw heatmaps ONCE
            print(f"  Calculating raw heatmaps (Grad-CAM and SHAP)...")
            heatmap_gc, heatmap_s = calculate_raw_heatmaps(model, shap_explainer, images, stroke_class_idx, device)
            
            # ================================================================
            # Step 3: Optimization Loop (Inner Loop over Alphas)
            # ================================================================
            
            print(f"  Evaluating {len(alphas_to_test)} alpha values...")
            for alpha in alphas_to_test:
                # Combine heatmaps with this alpha
                combined_heatmap = normalize_and_combine(heatmap_gc, heatmap_s, alpha)
                
                # Calculate IoU
                iou_score = calculate_iou(combined_heatmap, gt_mask)
                
                # Store result
                results[float(alpha)].append(iou_score)
            
            processed_stroke_count += 1
            gc.collect()
    
    # ========================================================================
    # Step 4: Analyze and Report Results
    # ========================================================================
    
    print(f"\n{'='*80}")
    print(f"Optimization Complete")
    print(f"{'='*80}\n")
    
    if processed_stroke_count > 0:
        # Calculate average IoU for each alpha
        average_results = {}
        for alpha in alphas_to_test:
            avg_iou = np.mean(results[float(alpha)])
            average_results[float(alpha)] = avg_iou
        
        # Find optimal alpha
        optimal_alpha = max(average_results, key=average_results.get)
        best_score = average_results[optimal_alpha]
        
        # Print summary table
        summary_text = f"""
========================================
Grad-SHAP Alpha Optimization Results
========================================
Alpha | Average IoU Score
----------------------------------------"""
        
        for alpha in sorted(alphas_to_test):
            avg_iou = average_results[float(alpha)]
            alpha_label = ""
            if alpha == 0.0:
                alpha_label = " (Pure SHAP)"
            elif alpha == 1.0:
                alpha_label = " (Pure Grad-CAM)"
            summary_text += f"\n{alpha:5.1f} | {avg_iou:.4f}{alpha_label}"
        
        summary_text += f"""
========================================

Optimal Alpha found: {optimal_alpha:.2f}
Best Average IoU Score: {best_score:.4f}
Total Images Evaluated: {processed_stroke_count}

Interpretation:
- Alpha = 0.0: Pure SHAP method
- Alpha = 1.0: Pure Grad-CAM method
- Alpha = {optimal_alpha:.2f}: Optimal mix
"""
        
        print(summary_text)
        
        # Save summary to text file
        summary_file = output_path / 'optimization_summary.txt'
        with open(summary_file, 'w') as f:
            f.write(summary_text)
        print(f"[INFO] Summary saved to: {summary_file}")
        
        # Save detailed results as JSON
        results_json = {
            'model': args.model_name,
            'num_images_evaluated': processed_stroke_count,
            'optimal_alpha': float(optimal_alpha),
            'best_iou_score': float(best_score),
            'alpha_results': {str(k): {
                'average_iou': float(np.mean(v)),
                'std_iou': float(np.std(v)),
                'individual_scores': [float(x) for x in v]
            } for k, v in results.items()}
        }
        
        results_file = output_path / 'optimization_results.json'
        with open(results_file, 'w') as f:
            json.dump(results_json, f, indent=2)
        print(f"[INFO] Detailed results saved to: {results_file}")
        
        # ====================================================================
        # Generate Plot: Average IoU vs. Alpha
        # ====================================================================
        
        print(f"\n[INFO] Generating visualization plot...")
        
        alphas_sorted = sorted(average_results.keys())
        iou_values = [average_results[alpha] for alpha in alphas_sorted]
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        # Plot line
        ax.plot(alphas_sorted, iou_values, 'b-o', linewidth=2, markersize=8, label='Average IoU')
        
        # Mark optimal alpha
        ax.plot(optimal_alpha, best_score, 'r*', markersize=20, label=f'Optimal Alpha = {optimal_alpha:.2f}')
        
        # Mark pure methods
        ax.axvline(x=0.0, color='green', linestyle='--', alpha=0.5, label='Pure SHAP (α=0)')
        ax.axvline(x=1.0, color='orange', linestyle='--', alpha=0.5, label='Pure Grad-CAM (α=1)')
        
        # Labels and formatting
        ax.set_xlabel('Alpha (Mixing Parameter)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Average IoU Score', fontsize=12, fontweight='bold')
        ax.set_title(f'SHAM Optimization: IoU vs. Alpha\n(Model: {args.model_name}, Images: {processed_stroke_count})', 
                     fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=10)
        ax.set_xlim(-0.05, 1.05)
        
        # Add value labels on points
        for alpha, iou in zip(alphas_sorted, iou_values):
            ax.text(alpha, iou + 0.002, f'{iou:.4f}', ha='center', va='bottom', fontsize=8)
        
        plt.tight_layout()
        plot_file = output_path / 'optimization_plot.png'
        plt.savefig(plot_file, dpi=300, bbox_inches='tight')
        plt.close(fig)
        print(f"[INFO] Plot saved to: {plot_file}")
        
        # ====================================================================
        # Generate Recommendations
        # ====================================================================
        
        recommendation_text = f"""
========================================
Recommendations for Grad-SHAP Usage
========================================

Based on {processed_stroke_count} stroke images:

RECOMMENDED ALPHA: {optimal_alpha:.2f}
This achieves the best average IoU of {best_score:.4f}

Why this alpha?
- It optimally balances Grad-CAM and SHAP
- Grad-CAM contribution: {optimal_alpha:.1%}
- SHAP contribution: {1-optimal_alpha:.1%}

Performance Comparison:
- Pure SHAP (α=0.0):     {average_results[0.0]:.4f} IoU
- Optimal Mix (α={optimal_alpha:.2f}):  {best_score:.4f} IoU {'↑' if best_score > average_results[0.0] else '↓'} 
- Pure Grad-CAM (α=1.0): {average_results[1.0]:.4f} IoU {'↑' if best_score > average_results[1.0] else '↓'}

Implementation:
In evaluate_grad_shap.py, replace the Grad-SHAP calculation with:

    alpha = {optimal_alpha:.2f}
    heatmap_gs = (alpha * heatmap_gc_norm + (1 - alpha) * heatmap_s_norm) ** 0.9
    
    # Apply 10% Denoising
    threshold = 0.1 * heatmap_gs.max()
    heatmap_gs[heatmap_gs < threshold] = 0

This data-driven approach ensures optimal performance!
========================================
"""
        
        print(recommendation_text)
        
        rec_file = output_path / 'recommendations.txt'
        with open(rec_file, 'w') as f:
            f.write(recommendation_text)
        print(f"[INFO] Recommendations saved to: {rec_file}")
    
    else:
        print("[WARNING] No Stroke images were processed. Check data paths and predictions.")
    
    print(f"\n[INFO] All outputs saved to: {args.output_dir}\n")


if __name__ == '__main__':
    main()
