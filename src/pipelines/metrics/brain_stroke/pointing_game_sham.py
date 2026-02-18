#!/usr/bin/env python3
"""
SHAM Pointing Game Metric Evaluation

Evaluates whether the max activation pixel from SHAM explanations falls within
the ground-truth lesion mask (with tolerance radius).

Usage:
    python src/pipelines/metrics/brain_stroke/pointing_game_sham.py \\
        --dataset_config configs/datasets/brain_stroke.yaml \\
        --model_config configs/model.yaml \\
        --num_images 100 \\
        --tolerance_radius 5
"""

import argparse
import random
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tqdm import tqdm
import gc

import torch
from torch.utils.data import Dataset, DataLoader

# Add project root to path
sys.path.append(str(Path(__file__).resolve().parent.parent.parent.parent.parent))

from src.core.model import load_model, get_target_layer
from src.core.sham import create_sham_explainer, calculate_raw_heatmaps, calculate_sham
from src.utils.io_utils import load_config, create_output_directory
from src.utils.preprocessing import get_default_transforms


class GenericEvalDataset(Dataset):
    """Dataset wrapper for evaluation that supports both PNG and JPG formats."""
    
    def __init__(self, image_paths, transforms):
        self.image_paths = image_paths
        self.transforms = transforms
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = cv2.imread(img_path, cv2.IMREAD_COLOR)
        
        if image is None:
            raise ValueError(f"Failed to load image: {img_path}")
        
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        img_tensor = self.transforms(image)
        
        return img_tensor, 0  # Label unused in evaluation


def load_ground_truth_mask(mask_path: str) -> np.ndarray:
    """Load ground truth mask from file and resize to 224x224."""
    try:
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            return None
        
        if mask.shape != (224, 224):
            mask = cv2.resize(mask, (224, 224), interpolation=cv2.INTER_NEAREST)
        
        # Binarize mask (ensure it's 0 or 1)
        mask = (mask > 0).astype(np.uint8)
        return mask
    
    except Exception as e:
        print(f"  [WARNING] Error loading mask {mask_path}: {e}")
        return None


def load_brain_stroke_label_map(test_data_path: Path) -> dict:
    """Load {image_id: stroke_label} map from labels.csv."""
    labels_csv = test_data_path / "labels.csv"
    if not labels_csv.exists():
        raise FileNotFoundError(f"labels.csv not found at: {labels_csv}")
    df = pd.read_csv(labels_csv)
    return {str(row["image_id"]): int(row["Stroke"]) for _, row in df.iterrows()}


def compute_pointing_game_hit_rate(heatmap: np.ndarray, gt_mask: np.ndarray, 
                                   tolerance_radius: int = 7) -> int:
    """
    Calculate Pointing Game hit/miss for a heatmap.
    
    Returns:
        1 if "Hit", 0 if "Miss"
    """
    try:
        max_coord = np.unravel_index(np.argmax(heatmap), heatmap.shape)
        max_y, max_x = max_coord
        
        yy, xx = np.indices(heatmap.shape)
        
        distance_sq = (yy - max_y)**2 + (xx - max_x)**2
        
        radius_mask = distance_sq <= tolerance_radius**2
        
        intersection = np.logical_and(radius_mask, gt_mask > 0)
        
        return 1 if np.any(intersection) else 0
            
    except Exception as e:
        print(f"  [WARNING] Pointing Game calculation failed: {e}")
        return 0


def plot_all_metrics_summary(results_summary, output_path, tolerance_radius):
    """Create summary bar chart for all three methods."""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    methods = ['Grad-CAM', 'SHAP', 'SHAM']
    values = [
        results_summary['gc_hit_rate_mean'],
        results_summary['s_hit_rate_mean'],
        results_summary['gs_hit_rate_mean']
    ]
    errors = [
        results_summary['gc_hit_rate_std'],
        results_summary['s_hit_rate_std'],
        results_summary['gs_hit_rate_std']
    ]
    
    colors = ['#3498db', '#e74c3c', '#2ecc71']
    bars = ax.bar(methods, values, yerr=errors, capsize=10,
                 color=colors, alpha=0.8, edgecolor='black', linewidth=2)
    
    # Add value labels
    for bar, val in zip(bars, values):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
               f'{val:.3f}',
               ha='center', va='bottom', fontweight='bold', fontsize=11)
    
    ax.set_title(f'Pointing Game Hit Rate (Radius={tolerance_radius}px)', 
                fontsize=14, fontweight='bold')
    ax.set_ylabel('Hit Rate (0.0 - 1.0)', fontsize=12, fontweight='bold')
    ax.set_ylim(-0.1, 1.1)
    ax.grid(axis='y', linestyle='--', alpha=0.4)
    ax.tick_params(labelsize=11)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    
    print(f"[INFO] Summary plot saved: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description='SHAM Pointing Game Metric Evaluation'
    )
    parser.add_argument('--dataset_config', type=str, required=True,
                       help='Path to dataset config YAML')
    parser.add_argument('--model_config', type=str, required=True,
                       help='Path to model config YAML')
    parser.add_argument('--num_images', type=int, default=100,
                       help='Number of test images to evaluate')
    parser.add_argument('--num_samples', type=int, default=None,
                       help='Alias for --num_images')
    parser.add_argument('--tolerance_radius', type=int, default=5,
                       help='Tolerance radius (in pixels) for Pointing Game')
    parser.add_argument('--alpha', type=float, default=None,
                       help='Alpha value for SHAM. If not set, uses optimal alpha from config')
    parser.add_argument(
        '--eval_label',
        type=str,
        default='all',
        choices=['all', 'stroke', 'normal'],
        help="Which label subset to evaluate for brain_stroke"
    )
    parser.add_argument('--output_dir', type=str, default=None,
                       help='Output directory (default: results/{dataset}/pointing_game)')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed for reproducible sampling')
    
    args = parser.parse_args()
    effective_num_samples = args.num_samples if args.num_samples is not None else args.num_images
    
    # Load configs
    dataset_config = load_config(args.dataset_config)
    model_config = load_config(args.model_config)
    
    dataset_name = dataset_config['name']
    model_name = model_config['model_name']
    if dataset_name != 'brain_stroke':
        raise ValueError(
            "This script is dataset-specific and only supports 'brain_stroke'. "
            f"Got: '{dataset_name}'."
        )
    
    # Set output directory
    if args.output_dir is None:
        args.output_dir = f"results/{dataset_name}/{model_name}/pointing_game"
    
    output_path = Path(args.output_dir)
    radius_dir = output_path / f"pointing_game_radius_{args.tolerance_radius}"
    create_output_directory(radius_dir)
    
    # Get alpha
    if args.alpha is None:
        args.alpha = 0.5  # From optimization results
    
    print(f"\n{'='*80}")
    print(f"SHAM Pointing Game Evaluation")
    print(f"{'='*80}\n")
    print(f"Dataset: {dataset_name}")
    print(f"Model: {model_name}")
    print(f"Alpha: {args.alpha}")
    print(f"Eval Label: {args.eval_label}")
    print(f"Tolerance Radius: {args.tolerance_radius} pixels")
    print(f"Output: {radius_dir}\n")
    
    print("[STEP 1] Loading model...")
    
    # Dynamic weights loading
    weights_path = model_config['weights'].get(f'{dataset_name}_best')
    if not weights_path:
        raise ValueError(
            f"No weights found for dataset '{dataset_name}'. "
            f"Available: {list(model_config['weights'].keys())}"
        )
    
    print(f"[INFO] Using weights: {weights_path}")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = load_model(
        model_name,
        num_classes=dataset_config['num_classes'],
        weights_path=weights_path,
        device=str(device)
    )
    model.eval()
    
    print("[STEP 2] Loading test data...")
    
    # Brain Stroke path resolution
    test_data_path = Path(dataset_config['external_test_path'])
    test_images_dir = test_data_path / 'images'
    test_masks_dir = test_data_path / 'masks'
    image_pattern = '*.png'
    normal_class = 0  # Normal
    print(f"[INFO] Loading Brain Stroke from: {test_images_dir}")
    if args.eval_label != 'normal':
        print(f"[INFO] Skipping class 0 (Normal) predictions")
    else:
        print(f"[INFO] Keeping class 0 predictions (eval_label=normal)")
    
    # Load and shuffle images
    test_image_paths = sorted(test_images_dir.glob(image_pattern))

    label_map = load_brain_stroke_label_map(test_data_path)
    if args.eval_label != 'all':
        desired_value = 1 if args.eval_label == 'stroke' else 0
        test_image_paths = [
            p for p in test_image_paths
            if label_map.get(p.stem) == desired_value
        ]
    
    test_image_paths = test_image_paths[:effective_num_samples]
    
    print(f"[INFO] Loaded {len(test_image_paths)} test images")
    
    # Create dataset
    transforms = get_default_transforms()
    test_dataset = GenericEvalDataset(
        image_paths=[str(p) for p in test_image_paths],
        transforms=transforms
    )
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)
    
    print("[STEP 3] Initializing SHAP explainer...")
    
    # Use a few test images as background
    background_data = torch.stack([test_dataset[i][0] for i in range(min(8, len(test_dataset)))])
    background_data = background_data.to(device)
    
    shap_explainer = create_sham_explainer(model, background_data, device)
    target_layer = get_target_layer(model, model_name)
    
    print(f"\n[STEP 4] Evaluating {len(test_image_paths)} images...\n")
    
    grad_cam_hits = []
    shap_hits = []
    sham_hits = []
    
    processed_count = 0
    skipped_misclassified = 0
    skipped_no_mask = 0
    skipped_normal = 0
    
    for idx, (images, _) in enumerate(tqdm(test_loader, desc="Evaluating SHAM")):
        if processed_count >= effective_num_samples:
            break
        
        img_path = test_image_paths[idx]
        images = images.to(device)
        
        # Get prediction
        with torch.no_grad():
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            pred_class = torch.argmax(probs, dim=1).item()
        
        # Skip normal predictions unless explicitly evaluating the normal subset
        if args.eval_label != 'normal' and pred_class == normal_class:
            skipped_normal += 1
            continue
        
        # Check if mask exists
        mask_path = test_masks_dir / f"{img_path.stem}.png"
        gt_mask = load_ground_truth_mask(str(mask_path))
        
        if gt_mask is None:
            skipped_no_mask += 1
            continue
        
        try:
            # Compute heatmaps
            gc_heatmap, shap_heatmap = calculate_raw_heatmaps(
                model, shap_explainer, images, pred_class, target_layer, device
            )
            # Disable denoising to match old script logic (denoise_threshold=0)
            sham_heatmap = calculate_sham(gc_heatmap, shap_heatmap, alpha=args.alpha, denoise_threshold=0)
            
            # Compute Pointing Game for all three methods
            hit_gc = compute_pointing_game_hit_rate(gc_heatmap, gt_mask, args.tolerance_radius)
            hit_s = compute_pointing_game_hit_rate(shap_heatmap, gt_mask, args.tolerance_radius)
            hit_sham = compute_pointing_game_hit_rate(sham_heatmap, gt_mask, args.tolerance_radius)
            
            grad_cam_hits.append(hit_gc)
            shap_hits.append(hit_s)
            sham_hits.append(hit_sham)
            
            processed_count += 1
            gc.collect()
        
        except Exception as e:
            print(f"  ⚠️ Error processing image {img_path.name}: {e}")
            continue
    
    print(f"\n[STEP 5] Computing summary statistics...")
    print(f"[INFO] Processed {processed_count} images")
    print(f"[INFO] Skipped: {skipped_normal} (normal) | {skipped_misclassified} (misclassified) | {skipped_no_mask} (no mask)")
    
    if processed_count == 0:
        print("[ERROR] No images were processed. Check test data paths.")
        return
    
    results_summary = {
        'gc_hit_rate_mean': np.mean(grad_cam_hits),
        'gc_hit_rate_std': np.std(grad_cam_hits),
        's_hit_rate_mean': np.mean(shap_hits),
        's_hit_rate_std': np.std(shap_hits),
        'gs_hit_rate_mean': np.mean(sham_hits),
        'gs_hit_rate_std': np.std(sham_hits),
    }
    
    # Create DataFrame
    df_results = pd.DataFrame({
        'Grad-CAM': {
            'mean_hit_rate': results_summary['gc_hit_rate_mean'],
            'std_hit_rate': results_summary['gc_hit_rate_std']
        },
        'SHAP': {
            'mean_hit_rate': results_summary['s_hit_rate_mean'],
            'std_hit_rate': results_summary['s_hit_rate_std']
        },
        'SHAM': {
            'mean_hit_rate': results_summary['gs_hit_rate_mean'],
            'std_hit_rate': results_summary['gs_hit_rate_std']
        }
    }).T
    
    # Save CSV
    csv_path = radius_dir / 'pointing_game_results.csv'
    df_results.to_csv(csv_path)
    print(f"[INFO] Results saved to: {csv_path}\n")
    print(df_results)
    print()
    
    # Save summary text
    summary_text = f"""
{'='*80}
SHAM Pointing Game Evaluation Results
{'='*80}

Dataset: {dataset_name}
Model: {model_name}
Alpha: {args.alpha}
Number of Images Evaluated: {processed_count}
Tolerance Radius: {args.tolerance_radius} pixels

{'='*80}
POINTING GAME HIT RATE (Higher is Better)
{'='*80}
Metric Value: Mean ± Std. Dev.

- Grad-CAM:   {results_summary['gc_hit_rate_mean']:.4f} ± {results_summary['gc_hit_rate_std']:.4f}
- SHAP:       {results_summary['s_hit_rate_mean']:.4f} ± {results_summary['s_hit_rate_std']:.4f}
- SHAM:       {results_summary['gs_hit_rate_mean']:.4f} ± {results_summary['gs_hit_rate_std']:.4f}

Interpretation: Hit rate (%) where the max activation pixel falls within
(or within {args.tolerance_radius}px of) the actual lesion area.
{'='*80}
"""
    
    summary_file = radius_dir / 'evaluation_summary.txt'
    with open(summary_file, 'w') as f:
        f.write(summary_text)
    print(summary_text)
    print(f"[INFO] Summary saved to: {summary_file}")
    
    print("\n[STEP 6] Generating visualization...")
    
    plot_all_metrics_summary(
        results_summary,
        radius_dir / 'all_metrics_summary.png',
        args.tolerance_radius
    )
    
    print(f"\n{'='*80}")
    print(f"All outputs saved to: {radius_dir}")
    print(f"{'='*80}\n")


if __name__ == '__main__':
    main()
