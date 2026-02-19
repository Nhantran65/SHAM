#!/usr/bin/env python3
"""
SHAM Pointing Game Metric Evaluation

Evaluates whether the max activation pixel from SHAM explanations falls within
the ground-truth lesion mask (with tolerance radius).

Aligned with ISLES2022/BraTS2020: train split for SHAP background, gamma, no skip-by-prediction.

Usage:
    python src/pipelines/metrics/brisc2025/pointing_game_sham.py \\
        --dataset_config configs/datasets/brisc2025.yaml \\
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

import torch
from torch.utils.data import Dataset, DataLoader

# Add project root to path
sys.path.append(str(Path(__file__).resolve().parent.parent.parent.parent.parent))

from src.core.model import load_model, get_target_layer
from src.core.sham import create_sham_explainer, calculate_raw_heatmaps, calculate_sham
from src.utils.io_utils import load_config, create_output_directory
from src.utils.preprocessing import get_default_transforms

try:
    from .evaluate_fidelity import collect_brisc_train_background_images
except ImportError:
    from evaluate_fidelity import collect_brisc_train_background_images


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


def infer_brisc_class_from_name(img_path: Path) -> str:
    """Infer BRISC class from filename convention."""
    fname = img_path.name
    if "_gl_" in fname:
        return "glioma"
    if "_me_" in fname:
        return "meningioma"
    if "_pi_" in fname:
        return "pituitary"
    return "unknown"


def collect_brisc_positive_pairs(
    dataset_config: dict,
    num_images: int,
    seed: int,
    eval_class: str,
) -> list[tuple[str, str]]:
    """Collect (image_path, mask_path) pairs for tumor classes with valid masks."""
    seg_path = Path(dataset_config["segmentation_path"])
    test_images_dir = seg_path / "test" / "images"
    test_masks_dir = seg_path / "test" / "masks"

    pairs = []
    for img_path in sorted(test_images_dir.glob("*.jpg")):
        cls_name = infer_brisc_class_from_name(img_path)
        if eval_class != "all" and cls_name != eval_class:
            continue
        if cls_name == "unknown":
            continue
        mask_path = test_masks_dir / f"{img_path.stem}.png"
        if mask_path.exists():
            pairs.append((str(img_path), str(mask_path)))

    if len(pairs) < num_images:
        raise RuntimeError(
            f"Requested num_images={num_images}, but only {len(pairs)} positive samples "
            f"with valid masks for eval_class={eval_class}."
        )
    return random.Random(seed).sample(pairs, num_images)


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
    parser.add_argument('--num_background', type=int, default=8,
                       help='Number of train images for SHAP background')
    parser.add_argument('--tolerance_radius', type=int, default=10,
                       help='Tolerance radius (in pixels) for Pointing Game')
    parser.add_argument('--alpha', type=float, default=0.70)
    parser.add_argument('--threshold', type=float, default=0.3,
                       help='Frozen threshold metadata from optimization')
    parser.add_argument('--gamma', type=float, default=0.9)
    parser.add_argument(
        '--eval_class',
        type=str,
        default='all',
        choices=['all', 'glioma', 'meningioma', 'pituitary'],
        help="Which class to evaluate for BRISC2025",
    )
    parser.add_argument('--output_dir', type=str, default=None,
                       help='Output directory (default: results/{dataset}/pointing_game)')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed for reproducible sampling')
    
    args = parser.parse_args()
    effective_num = args.num_samples if args.num_samples is not None else args.num_images

    dataset_config = load_config(args.dataset_config)
    model_config = load_config(args.model_config)
    dataset_name = dataset_config["name"]
    model_name = model_config["model_name"]
    if dataset_name != "brisc2025":
        raise ValueError(f"This script only supports brisc2025, got {dataset_name}")

    if args.output_dir is None:
        args.output_dir = f"results/{dataset_name}/pointing_game"
    output_dir = Path(args.output_dir) / f"pointing_game_radius_{args.tolerance_radius}"
    create_output_directory(output_dir)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    print(f"\n{'='*80}")
    print("SHAM Pointing Game Evaluation")
    print(f"{'='*80}\n")
    print(f"Dataset: {dataset_name}")
    print(f"Model: {model_name}")
    print(f"Alpha: {args.alpha}  Threshold: {args.threshold}  Gamma: {args.gamma}")
    print(f"Eval Class: {args.eval_class}")
    print(f"Tolerance Radius: {args.tolerance_radius} px")
    print(f"Output: {output_dir}\n")
    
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
    target_layer = get_target_layer(model, model_name)
    
    print("[STEP 2] Loading positive (tumor) image/mask pairs...")
    pairs = collect_brisc_positive_pairs(
        dataset_config, num_images=effective_num, seed=args.seed, eval_class=args.eval_class
    )
    image_paths = [p[0] for p in pairs]
    mask_paths = [p[1] for p in pairs]
    print(f"[INFO] Loaded {len(pairs)} tumor samples (eval_class={args.eval_class})")
    
    transforms = get_default_transforms()
    test_dataset = GenericEvalDataset(image_paths=image_paths, transforms=transforms)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)
    
    print("[STEP 3] Initializing SHAP explainer...")
    
    # SHAP background from train split
    bg_paths = collect_brisc_train_background_images(
        dataset_config, num_background=args.num_background, seed=args.seed
    )
    bg_dataset = GenericEvalDataset(
        image_paths=bg_paths,
        transforms=transforms,
    )
    background_data = torch.stack([bg_dataset[i][0] for i in range(len(bg_dataset))]).to(device)
    shap_explainer = create_sham_explainer(model, background_data, device)
    
    print(f"\n[STEP 4] Evaluating {len(pairs)} images...\n")
    
    grad_cam_hits = []
    shap_hits = []
    sham_hits = []
    per_image_rows = []
    
    for idx, (images, _) in enumerate(tqdm(test_loader, desc="Pointing Game")):
        images = images.to(device)
        with torch.no_grad():
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            pred_class = torch.argmax(probs, dim=1).item()
            pred_prob = probs[0, pred_class].item()
        
        gt_mask = load_ground_truth_mask(mask_paths[idx])
        if gt_mask is None:
            continue
        
        gc_heatmap, shap_heatmap = calculate_raw_heatmaps(
            model, shap_explainer, images, pred_class, target_layer, device
        )
        sham_heatmap = calculate_sham(
            gc_heatmap, shap_heatmap,
            alpha=args.alpha, gamma=args.gamma, denoise_threshold=0.0
        )
        
        hit_gc = compute_pointing_game_hit_rate(gc_heatmap, gt_mask, args.tolerance_radius)
        hit_s = compute_pointing_game_hit_rate(shap_heatmap, gt_mask, args.tolerance_radius)
        hit_sham = compute_pointing_game_hit_rate(sham_heatmap, gt_mask, args.tolerance_radius)
        
        grad_cam_hits.append(hit_gc)
        shap_hits.append(hit_s)
        sham_hits.append(hit_sham)
        per_image_rows.append({
            "image_id": Path(mask_paths[idx]).stem,
            "pred_class": pred_class,
            "pred_prob": pred_prob,
            "hit_gradcam": hit_gc,
            "hit_shap": hit_s,
            "hit_sham": hit_sham,
        })
    
    if not per_image_rows:
        raise RuntimeError("No valid samples were processed.")

    print(f"\n[STEP 5] Computing summary statistics...")
    print(f"[INFO] Processed {len(per_image_rows)} images")
    
    results_summary = {
        'gc_hit_rate_mean': np.mean(grad_cam_hits),
        'gc_hit_rate_std': np.std(grad_cam_hits),
        's_hit_rate_mean': np.mean(shap_hits),
        's_hit_rate_std': np.std(shap_hits),
        'gs_hit_rate_mean': np.mean(sham_hits),
        'gs_hit_rate_std': np.std(sham_hits),
    }
    
    # Create DataFrame
    summary = {
        "dataset": dataset_name,
        "eval_class": args.eval_class,
        "alpha": args.alpha,
        "threshold": args.threshold,
        "gamma": args.gamma,
        "num_images": len(per_image_rows),
        "num_background": args.num_background,
        "tolerance_radius": args.tolerance_radius,
        "gradcam_mean": results_summary["gc_hit_rate_mean"],
        "gradcam_std": results_summary["gc_hit_rate_std"],
        "shap_mean": results_summary["s_hit_rate_mean"],
        "shap_std": results_summary["s_hit_rate_std"],
        "sham_mean": results_summary["gs_hit_rate_mean"],
        "sham_std": results_summary["gs_hit_rate_std"],
    }

    per_image_df = pd.DataFrame(per_image_rows)
    per_image_df.to_csv(output_dir / "pointing_game_per_image.csv", index=False)
    pd.DataFrame({
        "method": ["Grad-CAM", "SHAP", "SHAM"],
        "mean_hit_rate": [results_summary["gc_hit_rate_mean"], results_summary["s_hit_rate_mean"], results_summary["gs_hit_rate_mean"]],
        "std_hit_rate": [results_summary["gc_hit_rate_std"], results_summary["s_hit_rate_std"], results_summary["gs_hit_rate_std"]],
    }).to_csv(output_dir / "pointing_game_results.csv", index=False)
    pd.Series(summary).to_json(output_dir / "summary.json", indent=2)
    print(pd.DataFrame({
        "method": ["Grad-CAM", "SHAP", "SHAM"],
        "mean_hit_rate": [results_summary["gc_hit_rate_mean"], results_summary["s_hit_rate_mean"], results_summary["gs_hit_rate_mean"]],
        "std_hit_rate": [results_summary["gc_hit_rate_std"], results_summary["s_hit_rate_std"], results_summary["gs_hit_rate_std"]],
    }).to_string())
    print()

    # Save summary text
    summary_text = f"""
{'='*80}
SHAM Pointing Game Evaluation Results
{'='*80}

Dataset: {dataset_name}
Model: {model_name}
Alpha: {args.alpha}  Threshold: {args.threshold}  Gamma: {args.gamma}
Number of Images Evaluated: {len(per_image_rows)}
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
    
    summary_file = output_dir / 'evaluation_summary.txt'
    with open(summary_file, 'w') as f:
        f.write(summary_text)
    print(summary_text)
    print(f"[INFO] Summary saved to: {summary_file}")
    
    print("\n[STEP 6] Generating visualization...")
    
    plot_all_metrics_summary(
        results_summary,
        output_dir / 'pointing_game_summary.png',
        args.tolerance_radius
    )
    
    print(f"\n{'='*80}")
    print(f"All outputs saved to: {output_dir}")
    print(f"{'='*80}\n")


if __name__ == '__main__':
    main()
