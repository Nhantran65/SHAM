#!/usr/bin/env python3
"""
SHAM Alpha Optimization Pipeline

Finds optimal alpha parameter for SHAM by maximizing IoU on test images.
Uses config-based approach for dataset and model specification.

Usage:
    python src/pipelines/optimize_alpha.py \\
        --dataset_config configs/datasets/brain_stroke.yaml \\
        --model_config configs/model.yaml \\
        --num_images 50 \\
        --num_alphas 21
"""

import sys
import argparse
from pathlib import Path
import json
import numpy as np
import torch
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tqdm import tqdm

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.core.model import load_model, get_target_layer
from src.core.data_loader import StrokeCTDataset
from src.core.sham import create_sham_explainer, calculate_raw_heatmaps, calculate_sham
from src.metrics.iou import calculate_iou, load_ground_truth_mask
from src.utils.io_utils import load_config, save_json, save_text, create_output_directory
from src.utils.preprocessing import get_default_transforms


def main():
    parser = argparse.ArgumentParser(description='SHAM Alpha Optimization')
    parser.add_argument('--dataset_config', type=str, required=True,
                       help='Path to dataset config YAML')
    parser.add_argument('--model_config', type=str, required=True,
                       help='Path to model config YAML')
    parser.add_argument('--num_images', type=int, default=50,
                       help='Number of stroke images to evaluate')
    parser.add_argument('--num_alphas', type=int, default=21,
                       help='Number of alpha values to test (0 to 1)')
    parser.add_argument('--output_dir', type=str, default=None,
                       help='Output directory (default: results/{dataset}/convnext_base/alpha_optimization)')
    
    args = parser.parse_args()
    
    # Load configs
    dataset_config = load_config(args.dataset_config)
    model_config = load_config(args.model_config)
    
    # Set output directory
    if args.output_dir is None:
        dataset_name = dataset_config['name']
        args.output_dir = f"results/{dataset_name}/convnext_base/alpha_optimization"
    
    output_dir = create_output_directory(args.output_dir)
    
    print(f"\n{'='*80}")
    print(f"SHAM Alpha Optimization")
    print(f"{'='*80}\n")
    print(f"Dataset: {dataset_config['name']}")
    print(f"Model: {model_config['model_name']}")
    print(f"Output: {args.output_dir}\n")
    
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[INFO] Using device: {device}")
    
    # Load model
    print("\n[STEP 1] Loading model...")
    weights_path = model_config['weights']['brain_stroke_best']  # Use brain_stroke for now
    model = load_model(
        model_name=model_config['model_name'],
        num_classes=dataset_config['num_classes'],
        weights_path=weights_path,
        device=str(device)
    )
    
    target_layer = get_target_layer(model, model_config['model_name'])
    
    # Prepare data
    print("\n[STEP 2] Loading test data...")
    transform = get_default_transforms(image_size=224)
    
    # Load test images with masks
    test_data_path = Path(dataset_config['external_test_path'])
    test_images_dir = test_data_path / 'images'
    test_masks_dir = test_data_path / 'masks'
    
    # Get list of test images with masks
    test_image_paths = sorted(test_images_dir.glob('*.png'))[:args.num_images]
    
    test_images = []
    test_labels = []
    test_mask_paths = []
    
    for img_path in test_image_paths:
        image_id = img_path.stem
        mask_path = test_masks_dir / f"{image_id}.png"
        
        if mask_path.exists():
            test_images.append(str(img_path))
            test_labels.append(1)  # Stroke = 1
            test_mask_paths.append(str(mask_path))
    
    print(f"[INFO] Found {len(test_images)} test images with masks")
    
    test_dataset = StrokeCTDataset(test_images, test_labels, transform=transform)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=4)
    
    # Initialize SHAP explainer
    print("\n[STEP 3] Initializing SHAP explainer...")
    # Use a few test images as background
    background_data = torch.stack([test_dataset[i][0] for i in range(min(16, len(test_dataset)))])
    background_data = background_data.to(device)
    
    explainer = create_sham_explainer(model, background_data, device)
    
    # Define alpha range
    alphas_to_test = np.linspace(0, 1, args.num_alphas)
    print(f"[INFO] Testing {args.num_alphas} alpha values from 0.0 to 1.0")
    
    # Store results
    results = {float(alpha): [] for alpha in alphas_to_test}
    
    # Main optimization loop
    print(f"\n[STEP 4] Processing {len(test_images)} images...")
    
    for idx, ((image_tensor, label), mask_path) in enumerate(tqdm(
        zip(test_loader, test_mask_paths),
        total=len(test_mask_paths),
        desc="Optimizing alpha"
    )):
        image_tensor = image_tensor.to(device)
        
        # Get model prediction
        with torch.no_grad():
            outputs = model(image_tensor)
            probs = torch.softmax(outputs, dim=1)
            pred_class = probs.argmax(dim=1).item()
        
        # Skip if predicted as Normal
        if pred_class == 0:
            continue
        
        # Load ground truth mask
        gt_mask = load_ground_truth_mask(mask_path)
        if gt_mask is None:
            continue
        
        # Calculate raw heatmaps ONCE
        heatmap_gc, heatmap_s = calculate_raw_heatmaps(
            model, explainer, image_tensor, pred_class, target_layer, device
        )
        
        # Test all alpha values
        for alpha in alphas_to_test:
            # Combine with SHAM
            sham_heatmap = calculate_sham(
                heatmap_gc, heatmap_s,
                alpha=alpha,
                gamma=model_config['sham']['gamma_correction']
            )
            
            # Calculate IoU
            iou_score = calculate_iou(sham_heatmap, gt_mask, threshold=0.5)
            results[float(alpha)].append(iou_score)
    
    # Analyze results
    print(f"\n[STEP 5] Analyzing results...")
    
    average_results = {}
    for alpha in alphas_to_test:
        scores = results[float(alpha)]
        if scores:
            average_results[float(alpha)] = {
                'mean': np.mean(scores),
                'std': np.std(scores),
                'count': len(scores)
            }
    
    # Find optimal alpha
    optimal_alpha = max(average_results, key=lambda k: average_results[k]['mean'])
    best_score = average_results[optimal_alpha]['mean']
    
    print(f"\n{'='*80}")
    print(f"Optimization Results")
    print(f"{'='*80}\n")
    print(f"Optimal Alpha: {optimal_alpha:.2f}")
    print(f"Best Mean IoU: {best_score:.4f}")
    print(f"Images Processed: {average_results[optimal_alpha]['count']}\n")
    
    # Save results
    results_json = {
        'dataset': dataset_config['name'],
        'model': model_config['model_name'],
        'num_images': sum(len(v) for v in results.values()) // len(alphas_to_test),
        'optimal_alpha': float(optimal_alpha),
        'best_mean_iou': float(best_score),
        'alpha_results': {
            str(k): {
                'mean': float(v['mean']),
                'std': float(v['std']),
                'count': int(v['count'])
            } for k, v in average_results.items()
        }
    }
    
    save_json(results_json, output_dir / 'optimization_results.json')
    
    # Create visualization
    print("\n[STEP 6] Creating visualization...")
    
    alphas_sorted = sorted(average_results.keys())
    iou_means = [average_results[a]['mean'] for a in alphas_sorted]
    
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(alphas_sorted, iou_means, 'b-o', linewidth=2, markersize=8, label='Mean IoU')
    ax.plot(optimal_alpha, best_score, 'r*', markersize=20, 
            label=f'Optimal α={optimal_alpha:.2f}')
    ax.axvline(x=0.0, color='green', linestyle='--', alpha=0.5, label='Pure SHAP')
    ax.axvline(x=1.0, color='orange', linestyle='--', alpha=0.5, label='Pure Grad-CAM')
    
    ax.set_xlabel('Alpha (α)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Mean IoU Score', fontsize=12, fontweight='bold')
    ax.set_title(f'SHAM Alpha Optimization - {dataset_config["name"]}', 
                fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=10)
    ax.set_xlim(-0.05, 1.05)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'optimization_plot.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"\n[INFO] All results saved to: {output_dir}\n")


if __name__ == '__main__':
    main()
