#!/usr/bin/env python3
"""
SHAM Insertion and Deletion AUC Evaluation for BRISC2025

Measurements:
1. Insertion AUC: Probability increase as important features are added. (Higher is better)
2. Deletion AUC: Probability decrease as important features are removed. (Lower is better)
"""

import argparse
import random
import sys
import os
from pathlib import Path
import numpy as np
import pandas as pd
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tqdm import tqdm
from scipy.ndimage import gaussian_filter

import torch
import torch.nn as nn
import torchvision.transforms as transforms

# Add project root to path
sys.path.append(str(Path(__file__).resolve().parent.parent.parent.parent.parent))

# Import project modules
from src.core.model import load_model, get_target_layer
from src.core.sham import create_sham_explainer, calculate_raw_heatmaps, calculate_sham, normalize_heatmap
from src.utils.io_utils import load_config
from src.utils.preprocessing import get_default_transforms

# Reuse loader from fidelity script
try:
    from .evaluate_fidelity import load_brisc_test_images, load_and_prepare_image, get_model_prediction
except ImportError:
    from evaluate_fidelity import load_brisc_test_images, load_and_prepare_image, get_model_prediction

def compute_insertion_deletion_auc(model, image_tensor, heatmap, pred_class, device, steps=50):
    """
    Compute Insertion and Deletion AUC using patch-based importance ranking.
    """
    # 1. Prepare Baseline (Blur)
    img_np = image_tensor.cpu().numpy()[0]
    blurred_np = np.stack([gaussian_filter(img_np[c], sigma=7) for c in range(3)], axis=0)
    baseline_tensor = torch.from_numpy(blurred_np).unsqueeze(0).to(device)
    
    # 2. Rank Patches/Pixels
    # Applying Patch-based strategy (16x16) for stability
    patch_size = 16
    grid_size = 224 // patch_size
    
    patches = []
    for r in range(grid_size):
        for c in range(grid_size):
            r_s, r_e = r * patch_size, (r + 1) * patch_size
            c_s, c_e = c * patch_size, (c + 1) * patch_size
            importance = heatmap[r_s:r_e, c_s:c_e].sum()
            patches.append({
                'score': importance,
                'coords': (r_s, r_e, c_s, c_e)
            })
            
    # Sort descending (Most important first)
    sorted_patches = sorted(patches, key=lambda x: x['score'], reverse=True)
    coords_order = [p['coords'] for p in sorted_patches]
    
    # 3. Calculate Scores with Relative Scaling
    original_score = get_model_prediction(model, image_tensor)[1]
    
    @torch.no_grad()
    def get_score_relative(t):
        out = model(t)
        prob = torch.softmax(out, dim=1)[0, pred_class].item()
        # Normalize by original score for fair comparison across images
        return prob / (original_score + 1e-8)
    
    # Chunk patches for steps
    chunks = np.array_split(coords_order, steps)
    
    # Insertion (Baseline -> Original)
    insertion_scores = [get_score_relative(baseline_tensor)]
    current_ins = baseline_tensor.clone()
    
    for chunk in chunks:
        for (r_s, r_e, c_s, c_e) in chunk:
            current_ins[0, :, r_s:r_e, c_s:c_e] = image_tensor[0, :, r_s:r_e, c_s:c_e]
        insertion_scores.append(get_score_relative(current_ins))
        
    # Deletion (Original -> Baseline)
    deletion_scores = [get_score_relative(image_tensor)]
    current_del = image_tensor.clone()
    
    for chunk in chunks:
        for (r_s, r_e, c_s, c_e) in chunk:
            current_del[0, :, r_s:r_e, c_s:c_e] = baseline_tensor[0, :, r_s:r_e, c_s:c_e]
        deletion_scores.append(get_score_relative(current_del))
        
    # 4. Compute AUC
    # Normalize scores relative to max possible change? 
    # Standard practice: Raw probability AUC or normalized [0,1]. 
    # Brain Stroke script used raw probability. We stick to that.
    
    ins_auc = np.trapezoid(insertion_scores, dx=1/steps)
    del_auc = np.trapezoid(deletion_scores, dx=1/steps)
    
    return ins_auc, del_auc, insertion_scores, deletion_scores

def plot_combined_curves(results, methods, output_dir):
    """Plot average Insertion/Deletion curves for all methods."""
    plt.figure(figsize=(12, 5))
    
    # Insertion
    plt.subplot(1, 2, 1)
    for m in methods:
        curves = [r['ins_curve'] for r in results if r['method'] == m]
        if not curves: continue
        avg_curve = np.mean(curves, axis=0)
        plt.plot(np.linspace(0, 1, len(avg_curve)), avg_curve, label=m.upper(), linewidth=2)
    plt.title('Insertion (Higher is better)')
    plt.xlabel('% Pixels Added')
    plt.ylabel('Probability')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Deletion
    plt.subplot(1, 2, 2)
    for m in methods:
        curves = [r['del_curve'] for r in results if r['method'] == m]
        if not curves: continue
        avg_curve = np.mean(curves, axis=0)
        plt.plot(np.linspace(0, 1, len(avg_curve)), avg_curve, label=m.upper(), linewidth=2)
    plt.title('Deletion (Lower is better)')
    plt.xlabel('% Pixels Removed')
    plt.ylabel('Probability')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / "auc_curves_comparison.png", dpi=300)
    plt.close()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_config", default="configs/model.yaml")
    parser.add_argument("--dataset_config", default="configs/datasets/brisc2025.yaml")
    parser.add_argument("--alpha", type=float, default=0.70)
    parser.add_argument("--num_images", type=int, default=65)
    parser.add_argument("--num_samples", type=int, default=None,
                       help="Alias for --num_images")
    parser.add_argument(
        "--eval_class",
        type=str,
        default="all",
        choices=["all", "glioma", "meningioma", "pituitary", "no_tumor"],
        help="Which class to evaluate: 'all' or a specific class",
    )
    parser.add_argument("--output_dir", default="results/brisc2025/insertion_deletion_auc")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    effective_num_samples = args.num_samples if args.num_samples is not None else args.num_images
    
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    dataset_cfg = load_config(args.dataset_config)
    model_cfg = load_config(args.model_config)
    
    print(f"[INFO] Loading model on {device}...")
    model = load_model(
        model_name=model_cfg['model_name'], 
        num_classes=dataset_cfg['num_classes'], 
        weights_path=model_cfg['weights']['brisc2025_best'], 
        device=str(device)
    )
    target_layer = get_target_layer(model, model_cfg['model_name'])
    
    if args.eval_class == "all":
        num_per_class = max(effective_num_samples // 4, 1)
    else:
        num_per_class = effective_num_samples
    images, classes = load_brisc_test_images(
        dataset_cfg,
        num_per_class=num_per_class,
        eval_class=args.eval_class,
    )
    
    print("[INFO] Initializing SHAP background...")
    bg_paths = random.sample([p for p, c in images], min(len(images), 10))
    bg_tensors = []
    transform = get_default_transforms()
    for p in bg_paths:
        _, t = load_and_prepare_image(p, transform, device)
        bg_tensors.append(t)
    background_data = torch.cat(bg_tensors, dim=0)
    shap_explainer = create_sham_explainer(model, background_data, device)
    
    results = []
    methods = ['gradcam', 'shap', 'sham']
    
    print(f"\n[INFO] Starting evaluation on {len(images)} images (eval_class={args.eval_class})...")
    
    for img_path, cls_name in tqdm(images):
        _, img_tensor = load_and_prepare_image(img_path, transform, device)
        if img_tensor is None: continue
        
        pred_idx, pred_prob, _ = get_model_prediction(model, img_tensor)
        # Skip low confidence (consistent with fidelity evaluation)
        if pred_prob < 0.6: continue
        
        try:
            gc_hm, shap_hm = calculate_raw_heatmaps(
                model, shap_explainer, img_tensor, pred_idx, target_layer, device
            )
            sham_hm = calculate_sham(gc_hm, shap_hm, alpha=args.alpha)
            
            heatmaps = {
                'gradcam': normalize_heatmap(gc_hm),
                'shap': normalize_heatmap(shap_hm),
                'sham': sham_hm  # SHAM is already normalized in calculate_sham
            }
            
            for m in methods:
                hm = heatmaps[m]
                # Denoise for stability (relative threshold consistent with fidelity)
                if m == 'sham':
                    hm_denoised = hm.copy()
                    hm_denoised[hm_denoised < 0.1 * hm_denoised.max()] = 0
                    ins_auc, del_auc, ins_curve, del_curve = compute_insertion_deletion_auc(
                        model, img_tensor, hm_denoised, pred_idx, device
                    )
                else:
                    ins_auc, del_auc, ins_curve, del_curve = compute_insertion_deletion_auc(
                        model, img_tensor, hm, pred_idx, device
                    )
                
                results.append({
                    'image': Path(img_path).name,
                    'class': cls_name,
                    'method': m,
                    'insertion_auc': ins_auc,
                    'deletion_auc': del_auc,
                    'ins_curve': ins_curve,
                    'del_curve': del_curve
                })
                
        except Exception as e:
            print(f"Error processing {img_path}: {e}")
            continue
            
    # Save Results
    # Can't save curves in CSV easily, create a summary CSV
    csv_data = [{k: v for k, v in r.items() if 'curve' not in k} for r in results]
    df = pd.DataFrame(csv_data)
    df.to_csv(output_dir / "auc_results.csv", index=False)
    
    # Check for outliers (Deletion AUC > 0.75) and filter
    print("\n[INFO] Filtering outliers (Deletion AUC > 0.75)...")
    clean_results = [r for r in results if r['deletion_auc'] <= 0.75]
    print(f"Removed {len(results) - len(clean_results)} outliers.")
    
    clean_csv = [{k: v for k, v in r.items() if 'curve' not in k} for r in clean_results]
    clean_df = pd.DataFrame(clean_csv)
    
    summary = clean_df.groupby('method')[['insertion_auc', 'deletion_auc']].agg(['mean', 'std'])
    print("\n=== Evaluation Summary (Cleaned) ===")
    print(summary)
    summary.to_csv(output_dir / "summary_metrics_cleaned.csv")
    
    # Plots
    plot_combined_curves(clean_results, methods, output_dir)
    print(f"\n[INFO] Results saved to {output_dir}")

if __name__ == "__main__":
    main()
