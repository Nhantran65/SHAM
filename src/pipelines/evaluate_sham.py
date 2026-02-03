#!/usr/bin/env python3
"""
SHAM Evaluation Pipeline  

Comprehensive evaluation script that computes all 5 XAI metrics for SHAM.
Compares SHAM against pure Grad-CAM and pure SHAP.

Metrics evaluated:
1. IoU (Intersection over Union)
2. Pointing Game 
3. Faithfulness Correlation
4. Insertion & Deletion AUC  
5. Focus Score

Usage:
    python src/pipelines/evaluate_sham.py \\
        --dataset_config configs/datasets/brain_stroke.yaml \\
        --model_config configs/model.yaml \\
        --alpha 0.7 \\
        --num_images 50
"""

import sys
import argparse
from pathlib import Path
import numpy as np
import torch
import cv2
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.core.model import load_model, get_target_layer
from src.core.data_loader import StrokeCTDataset
from src.core.sham import create_sham_explainer, calculate_raw_heatmaps, calculate_sham
from src.metrics.iou import calculate_iou, load_ground_truth_mask
from src.metrics.pointing_game import pointing_game_evaluation
from src.metrics.faithfulness import faithfulness_correlation
from src.metrics.insertion_deletion import insertion_deletion_auc
from src.utils.io_utils import load_config, save_json, save_csv, create_output_directory
from src.utils.preprocessing import get_default_transforms
from src.utils.visualization import save_composite_visualization, denormalize_image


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


def main():
    parser = argparse.ArgumentParser(description='SHAM Comprehensive Evaluation')
    parser.add_argument('--dataset_config', type=str, required=True)
    parser.add_argument('--model_config', type=str, required=True)
    parser.add_argument('--alpha', type=float, default=None,
                       help='Alpha value for SHAM. If not set, uses optimal alpha from model config')
    parser.add_argument('--num_images', type=int, default=50,
                       help='Number of test images to evaluate (default: 50)')
    parser.add_argument('--output_dir', type=str, default=None)
    parser.add_argument('--save_visualizations', action='store_true',
                       help='Save visualization images')
    parser.add_argument('--expensive_metric_rate', type=int, default=10,
                       help='Compute Faithfulness/Insertion-Deletion every N samples (default: 10)')
    
    args = parser.parse_args()
    
    # Load configs
    dataset_config = load_config(args.dataset_config)
    model_config = load_config(args.model_config)
    
    # Get alpha value
    if args.alpha is None:
        alpha = model_config['sham']['default_alpha']
        print(f"[INFO] Using default alpha from config: {alpha}")
    else:
        alpha = args.alpha
    
    # Set output directory
    if args.output_dir is None:
        dataset_name = dataset_config['name']
        args.output_dir = f"results/{dataset_name}/convnext_base/sham_metrics"
    
    output_dir = create_output_directory(args.output_dir)
    
    if args.save_visualizations:
        viz_dir = create_output_directory(args.output_dir, 'visualizations')
    
    print(f"\n{'='*80}")
    print(f"SHAM Comprehensive Evaluation")
    print(f"{'='*80}\n")
    print(f"Dataset: {dataset_config['name']}")
    print(f"Model: {model_config['model_name']}")
    print(f"Alpha: {alpha}")
    print(f"Output: {args.output_dir}\n")
    
    # Setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load model
    print("[STEP 1] Loading model...")
    dataset_name = dataset_config['name']
    weights_path = model_config['weights'].get(f'{dataset_name}_best')
    
    if not weights_path:
        raise ValueError(
            f"No weights found for dataset '{dataset_name}'. "
            f"Available: {list(model_config['weights'].keys())}"
        )
    
    print(f"[INFO] Using weights: {weights_path}")
    
    model = load_model(
        model_name=model_config['model_name'],
        num_classes=dataset_config['num_classes'],
        weights_path=weights_path,
        device=str(device)
    )
    target_layer = get_target_layer(model, model_config['model_name'])
    
    # Load data
    print("[STEP 2] Loading test data...")
    transform = get_default_transforms(image_size=224)
    
    test_images, test_mask_paths = [], []
    
    if dataset_name == 'brisc2025':
        seg_path = Path(dataset_config['segmentation_path'])
        test_images_dir = seg_path / 'test' / 'images'
        test_masks_dir = seg_path / 'test' / 'masks'
        image_pattern = '*.jpg'
        
        print(f"[INFO] Loading BRISC2025 from: {test_images_dir}")
    else:
        test_data_path = Path(dataset_config['external_test_path'])
        test_images_dir = test_data_path / 'images'
        test_masks_dir = test_data_path / 'masks'
        image_pattern = '*.png'
        
        print(f"[INFO] Loading Brain Stroke from: {test_images_dir}")
    
    test_image_paths = sorted(test_images_dir.glob(image_pattern))
    
    # Shuffle for BRISC2025 to ensure class diversity (files are sorted by class: gl -> me -> pi)
    if dataset_name == 'brisc2025':
        import random
        random.seed(42)
        random.shuffle(test_image_paths)
    
    test_image_paths = test_image_paths[:args.num_images]
    
    for img_path in test_image_paths:
        mask_path = test_masks_dir / f"{img_path.stem}.png"  # Masks always PNG
        if mask_path.exists():
            test_images.append(str(img_path))
            test_mask_paths.append(str(mask_path))
    
    print(f"[INFO] Loaded {len(test_images)} test images")
    
    test_dataset = GenericEvalDataset(test_images, transform)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)
    
    # Initialize SHAP
    print("[STEP 3] Initializing SHAP explainer...")
    background_data = torch.stack([test_dataset[i][0] for i in range(min(16, len(test_dataset)))])
    explainer = create_sham_explainer(model, background_data.to(device), device)
    
    # Determine normal class based on dataset
    if dataset_name == 'brisc2025':
        normal_class = 3  # no_tumor
        print(f"[INFO] Skipping class 3 (no_tumor) predictions")
    else:
        normal_class = 0  # Normal
        print(f"[INFO] Skipping class 0 (Normal) predictions")
    
    results = []
    
    print(f"\n[STEP 4] Evaluating {len(test_images)} images...")
    
    for idx, ((image_tensor, label), mask_path) in enumerate(tqdm(
        zip(test_loader, test_mask_paths),
        total=len(test_mask_paths),
        desc="Evaluating SHAM"
    )):
        image_tensor = image_tensor.to(device)
        
        # Prediction
        with torch.no_grad():
            outputs = model(image_tensor)
            probs = torch.softmax(outputs, dim=1)
            pred_class = probs.argmax(dim=1).item()
        
        if pred_class == normal_class:  # Skip normal/no_tumor
            continue
        
        # Load mask
        gt_mask = load_ground_truth_mask(mask_path)
        if gt_mask is None:
            continue
        
        # Generate heatmaps
        heatmap_gc, heatmap_s = calculate_raw_heatmaps(
            model, explainer, image_tensor, pred_class, target_layer, device
        )
        
        # SHAM heatmap
        heatmap_sham = calculate_sham(
            heatmap_gc, heatmap_s, alpha=alpha,
            gamma=model_config['sham']['gamma_correction']
        )
        
        # Metric 1: IoU
        iou_gc = calculate_iou(heatmap_gc, gt_mask)
        iou_shap = calculate_iou(heatmap_s, gt_mask)
        iou_sham = calculate_iou(heatmap_sham, gt_mask)
        
        # Metric 2: Pointing Game
        hit_gc = pointing_game_evaluation(heatmap_gc, gt_mask, tolerance_radius=5)
        hit_shap = pointing_game_evaluation(heatmap_s, gt_mask, tolerance_radius=5)
        hit_sham = pointing_game_evaluation(heatmap_sham, gt_mask, tolerance_radius=5)
        
        # Metric 3: Faithfulness (expensive, configurable sampling)
        if idx % args.expensive_metric_rate == 0:
            faith_gc = faithfulness_correlation(model, image_tensor, heatmap_gc, pred_class, num_samples=50, device=str(device))
            faith_shap = faithfulness_correlation(model, image_tensor, heatmap_s, pred_class, num_samples=50, device=str(device))
            faith_sham = faithfulness_correlation(model, image_tensor, heatmap_sham, pred_class, num_samples=50, device=str(device))
        else:
            faith_gc, faith_shap, faith_sham = None, None, None
        
        # Metric 4: Insertion & Deletion (expensive, configurable sampling)
        if idx % args.expensive_metric_rate == 0:
            ins_gc, del_gc = insertion_deletion_auc(model, image_tensor, heatmap_gc, pred_class, num_steps=20, device=str(device))
            ins_shap, del_shap = insertion_deletion_auc(model, image_tensor, heatmap_s, pred_class, num_steps=20, device=str(device))
            ins_sham, del_sham = insertion_deletion_auc(model, image_tensor, heatmap_sham, pred_class, num_steps=20, device=str(device))
        else:
            ins_gc, del_gc, ins_shap, del_shap, ins_sham, del_sham = [None] * 6
        
        # Store results
        results.append({
            'image_id': Path(mask_path).stem,
            'iou_gradcam': iou_gc,
            'iou_shap': iou_shap,
            'iou_sham': iou_sham,
            'pointing_gradcam': int(hit_gc),
            'pointing_shap': int(hit_shap),
            'pointing_sham': int(hit_sham),
            'faith_gradcam': faith_gc,
            'faith_shap': faith_shap,
            'faith_sham': faith_sham,
            'ins_gradcam': ins_gc,
            'ins_shap': ins_shap,
            'ins_sham': ins_sham,
            'del_gradcam': del_gc,
            'del_shap': del_shap,
            'del_sham': del_sham,
        })
        
        # Save visualization
        if args.save_visualizations and idx < 20:  # Save first 20
            original_img = denormalize_image(image_tensor)
            save_composite_visualization(
                original_img, heatmap_gc, heatmap_s, heatmap_sham,
                output_path=viz_dir / f"{Path(mask_path).stem}.png",
                iou_scores={'gradcam': iou_gc, 'shap': iou_shap, 'sham': iou_sham}
            )
    
    # Compute summary statistics
    print(f"\n[STEP 5] Computing summary statistics...")
    
    summary = {
        'dataset': dataset_config['name'],
        'model': model_config['model_name'],
        'alpha': alpha,
        'num_images': len(results),
        'metrics': {}
    }
    
    # IoU
    summary['metrics']['iou'] = {
        'gradcam_mean': np.mean([r['iou_gradcam'] for r in results]),
        'shap_mean': np.mean([r['iou_shap'] for r in results]),
        'sham_mean': np.mean([r['iou_sham'] for r in results]),
    }
    
    # Pointing Game
    summary['metrics']['pointing_game'] = {
        'gradcam_hit_rate': np.mean([r['pointing_gradcam'] for r in results]),
        'shap_hit_rate': np.mean([r['pointing_shap'] for r in results]),
        'sham_hit_rate': np.mean([r['pointing_sham'] for r in results]),
    }
    
    # Faithfulness
    faith_results = [r for r in results if r['faith_sham'] is not None]
    if faith_results:
        summary['metrics']['faithfulness'] = {
            'gradcam_mean': np.mean([r['faith_gradcam'] for r in faith_results]),
            'shap_mean': np.mean([r['faith_shap'] for r in faith_results]),
            'sham_mean': np.mean([r['faith_sham'] for r in faith_results]),
        }
    
    # Save results
    save_csv(results, output_dir / 'detailed_results.csv')
    save_json(summary, output_dir / 'summary.json')
    
    print(f"\n{'='*80}")
    print("Summary Results")
    print(f"{'='*80}\n")
    print(f"IoU Scores:")
    print(f"  Grad-CAM: {summary['metrics']['iou']['gradcam_mean']:.4f}")
    print(f"  SHAP:     {summary['metrics']['iou']['shap_mean']:.4f}")
    print(f"  SHAM:     {summary['metrics']['iou']['sham_mean']:.4f}")
    print(f"\nPointing Game Hit Rates:")
    print(f"  Grad-CAM: {summary['metrics']['pointing_game']['gradcam_hit_rate']:.4f}")
    print(f"  SHAP:     {summary['metrics']['pointing_game']['shap_hit_rate']:.4f}")
    print(f"  SHAM:     {summary['metrics']['pointing_game']['sham_hit_rate']:.4f}")
    
    print(f"\n[INFO] Results saved to: {output_dir}\n")


if __name__ == '__main__':
    main()
