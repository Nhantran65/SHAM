#!/usr/bin/env python3
"""
SHAM Faithfulness and Fidelity Evaluation for Brain Stroke Dataset

Measurements:
1. Faithfulness Correlation (Spearman): Correlation between patch importance and logit drop.
2. Score Fidelity (AUC): Prediction probability preservation when masking (insertion).
3. Decision Fidelity (AUC): Classification label preservation when masking.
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
from scipy.stats import spearmanr

import torch
import torch.nn as nn
import torchvision.transforms.functional as F
import torchvision.transforms as transforms

# Add project root to path
sys.path.append(str(Path(__file__).resolve().parent.parent.parent.parent.parent))

# Import project modules
from src.core.model import load_model, get_target_layer
from src.core.sham import create_sham_explainer, calculate_raw_heatmaps, calculate_sham, normalize_heatmap
from src.utils.io_utils import load_config
from src.utils.preprocessing import get_default_transforms

def load_brain_stroke_test_images(dataset_config, num_images, eval_label='stroke'):
    """Load test images for Brain Stroke based on eval_label.
    
    Args:
        dataset_config: Dataset configuration dict
        num_images: Maximum number of images to load
        eval_label: 'all', 'stroke'/'1', or 'normal'/'0'
    """
    external_test_path = Path(dataset_config['external_test_path'])
    images_dir = external_test_path / 'images'
    labels_csv = external_test_path / 'labels.csv'
    
    if not labels_csv.exists():
        raise FileNotFoundError(f"Labels CSV not found: {labels_csv}")
        
    df = pd.read_csv(labels_csv)
    
    # Filter based on eval_label
    if eval_label in ['stroke', '1']:
        filtered_df = df[df['Stroke'] == 1]
        label_name = 'Stroke'
    elif eval_label in ['normal', '0']:
        filtered_df = df[df['Stroke'] == 0]
        label_name = 'Normal'
    else:  # 'all'
        filtered_df = df
        label_name = 'All'
    
    # Sample if needed
    if len(filtered_df) > num_images:
        filtered_df = filtered_df.sample(n=num_images, random_state=42)
    
    image_list = []
    print(f"[INFO] Loading {len(filtered_df)} {label_name} images...")
    
    for _, row in filtered_df.iterrows():
        image_id = str(row['image_id'])
        img_path = images_dir / f"{image_id}.png"
        if img_path.exists():
            image_list.append((str(img_path), label_name))
            
    return image_list

def load_brain_stroke_train_images(dataset_config, num_samples=16):
    """Load training images for SHAP background data."""
    processed_path = Path(dataset_config['processed_data_path'])
    train_path = processed_path / 'train'
    
    image_list = []
    # Load from all classes (Normal, Bleeding, Ischemia) for diverse background
    for class_name in ['Normal', 'Bleeding', 'Ischemia']:
        class_dir = train_path / class_name
        if class_dir.exists():
            class_images = list(class_dir.glob('*.png'))
            # Sample a few from each class
            sampled = random.sample(class_images, min(len(class_images), num_samples // 3))
            image_list.extend([str(p) for p in sampled])
    
    return image_list

def load_and_prepare_image(image_path, transform, device):
    image = cv2.imread(image_path)
    if image is None: return None, None
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, (224, 224))
    tensor = transform(image).unsqueeze(0).to(device)
    return image, tensor

def get_model_prediction(model, tensor):
    with torch.no_grad():
        outputs = model(tensor)
        probs = torch.softmax(outputs, dim=1)
        pred_idx = torch.argmax(probs, dim=1).item()
        logit = outputs[0, pred_idx].item()
    return pred_idx, probs[0, pred_idx].item(), logit

# ============================================================================
# FAITHFULNESS
# ============================================================================
def compute_faithfulness(model, image_tensor, heatmap, pred_class, original_logit, 
                        num_iterations=200, grid_size=14):
    """
    Compute Faithfulness Correlation (Spearman).
    Perturbs patches and measures correlation between heatmap sum in patch and logit drop.
    """
    img_size = 224
    patch_size = img_size // grid_size
    num_patches = grid_size * grid_size
    
    # Prepare blur baseline
    blurred_tensor = F.gaussian_blur(image_tensor, kernel_size=(21, 21), sigma=(7.0, 7.0))
    
    attribution_sums = []
    logit_diffs = []
    
    # Stratified sampling of subset sizes
    subset_sizes = [0.1, 0.2, 0.3, 0.4, 0.5]
    iterations_per_size = num_iterations // len(subset_sizes)
    
    for size in subset_sizes:
        num_patches_to_perturb = int(num_patches * size)
        
        for _ in range(iterations_per_size):
            patch_indices = np.random.choice(num_patches, size=num_patches_to_perturb, replace=False)
            
            perturbed_tensor = image_tensor.clone()
            attr_sum = 0
            
            for idx in patch_indices:
                r = idx // grid_size
                c = idx % grid_size
                r_s, r_e = r * patch_size, (r + 1) * patch_size
                c_s, c_e = c * patch_size, (c + 1) * patch_size
                
                # Perturb
                perturbed_tensor[0, :, r_s:r_e, c_s:c_e] = blurred_tensor[0, :, r_s:r_e, c_s:c_e]
                
                # Sum attribution
                if r_e <= heatmap.shape[0] and c_e <= heatmap.shape[1]:
                    attr_sum += heatmap[r_s:r_e, c_s:c_e].sum()
            
            # Get perturbed logit
            with torch.no_grad():
                out = model(perturbed_tensor)
                pert_logit = out[0, pred_class].item()
                
            attribution_sums.append(attr_sum)
            logit_diffs.append(original_logit - pert_logit)
            
    # Compute Spearman correlation
    if np.std(attribution_sums) > 1e-6 and np.std(logit_diffs) > 1e-6:
        corr, _ = spearmanr(attribution_sums, logit_diffs)
        return corr
    return 0.0

# ============================================================================
# FIDELITY
# ============================================================================
def compute_fidelity(model, image_tensor, heatmap, pred_class, original_prob,
                    device, top_k_percentiles=[5, 10, 15, 20, 25, 30, 35, 40, 45, 50]):
    """
    Compute Score Fidelity (AUC) and Decision Fidelity (AUC).
    Uses Soft Masking + Blur Baseline.
    """
    blurred_tensor = F.gaussian_blur(image_tensor, kernel_size=(21, 21), sigma=(7.0, 7.0))
    
    score_fid_list = []
    decision_fid_list = []
    
    for percentile in top_k_percentiles:
        threshold = np.percentile(heatmap, 100 - percentile)
        mask = (heatmap >= threshold).astype(np.float32)
        
        # Soft Masking
        mask_t = torch.from_numpy(mask).unsqueeze(0).unsqueeze(0).to(device)
        soft_mask = F.gaussian_blur(mask_t, kernel_size=(11, 11), sigma=(1.5, 1.5))
        soft_mask = soft_mask.expand(1, 3, 224, 224)
        
        # Combine: Keep important (image), blur unimportant (baseline)
        masked_tensor = image_tensor * soft_mask + blurred_tensor * (1.0 - soft_mask)
        
        with torch.no_grad():
            out = model(masked_tensor)
            probs = torch.softmax(out, dim=1).cpu().numpy()[0]
            masked_prob = probs[pred_class]
            masked_class = np.argmax(probs)
            
        # Score Fidelity: 1 - |Prob_orig - Prob_masked|
        score_fid = 1.0 - abs(original_prob - masked_prob)
        
        # Decision Fidelity: 1 if class preserved
        decision_fid = 1.0 if masked_class == pred_class else 0.0
        
        score_fid_list.append(score_fid)
        decision_fid_list.append(decision_fid)
        
    # Calculate AUC
    x = np.array(top_k_percentiles) / 100.0
    dx = x[-1] - x[0]
    score_auc = np.trapezoid(score_fid_list, x) / dx if dx > 0 else score_fid_list[0]
    decision_auc = np.trapezoid(decision_fid_list, x) / dx if dx > 0 else decision_fid_list[0]
    
    return score_auc, decision_auc

def plot_metrics_summary(results_df, output_dir):
    """Generate summary plots."""
    methods = results_df['method'].unique()
    metrics = ['faithfulness', 'score_fidelity', 'decision_fidelity']
    
    for metric in metrics:
        means = []
        stds = []
        for m in methods:
            subset = results_df[results_df['method'] == m]
            means.append(subset[metric].mean())
            stds.append(subset[metric].std())
            
        plt.figure(figsize=(10, 6))
        bars = plt.bar(methods, means, yerr=stds, capsize=10, 
                      color=['#3498db', '#e74c3c', '#2ecc71'], alpha=0.8)
        
        plt.title(f'{metric.replace("_", " ").title()} Comparison', fontsize=14)
        plt.ylabel('Score / AUC')
        plt.ylim(-0.1, 1.1)
        plt.grid(axis='y', linestyle='--', alpha=0.3)
        
        for bar, val in zip(bars, means):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height(), f'{val:.3f}', 
                    ha='center', va='bottom', fontweight='bold')
            
        plt.savefig(output_dir / f'{metric}_comparison.png', dpi=300)
        plt.close()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_config", default="configs/model.yaml")
    parser.add_argument("--dataset_config", default="configs/datasets/brain_stroke.yaml")
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--num_images", type=int, default=135)
    parser.add_argument("--num_samples", type=int, default=None,
                       help="Alias for --num_images")
    parser.add_argument("--eval_label", type=str, default="stroke", 
                       choices=['all', 'stroke', 'normal', '0', '1'],
                       help="Which label to evaluate: 'all', 'stroke'/'1', or 'normal'/'0'")
    parser.add_argument("--output_dir", default="results/brain_stroke/fidelity_faithfulness")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    effective_num_samples = args.num_samples if args.num_samples is not None else args.num_images
    
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load Configurations
    dataset_cfg = load_config(args.dataset_config)
    model_cfg = load_config(args.model_config)
    
    # Load Model
    print(f"[INFO] Loading model on {device}...")
    model = load_model(
        model_name=model_cfg['model_name'], 
        num_classes=dataset_cfg['num_classes'], 
        weights_path=model_cfg['weights']['brain_stroke_best'], 
        device=str(device)
    )
    target_layer = get_target_layer(model, model_cfg['model_name'])
    
    # Load Data
    images = load_brain_stroke_test_images(
        dataset_cfg,
        num_images=effective_num_samples,
        eval_label=args.eval_label
    )
    
    # Setup Explainer
    print("[INFO] Initializing SHAP background...")
    # Load training images for diverse background data
    train_bg_paths = load_brain_stroke_train_images(dataset_cfg, num_samples=16)
    bg_tensors = []
    transform = get_default_transforms()
    for p in train_bg_paths:
        _, t = load_and_prepare_image(p, transform, device)
        if t is not None:
            bg_tensors.append(t)
    background_data = torch.cat(bg_tensors, dim=0)
    print(f"[INFO] SHAP background data shape: {background_data.shape}")
    shap_explainer = create_sham_explainer(model, background_data, device)
    
    # Run Evaluation
    results = []
    methods = ['gradcam', 'shap', 'sham']
    
    print(f"\n[INFO] Starting evaluation on {len(images)} images...")
    
    for img_path, cls_name in tqdm(images):
        _, img_tensor = load_and_prepare_image(img_path, transform, device)
        if img_tensor is None: continue
        
        # Get Model Prediction
        pred_idx, pred_prob, pred_logit = get_model_prediction(model, img_tensor)
        
        # Skip based on eval_label and confidence
        if args.eval_label in ['stroke', '1']:
            # For stroke evaluation, skip Normal predictions
            if pred_idx == 0: continue
        elif args.eval_label in ['normal', '0']:
            # For normal evaluation, skip Stroke predictions
            if pred_idx != 0: continue
        # For 'all', don't skip based on prediction
        
        if pred_prob < 0.6: continue
        
        # Compute Heatmaps
        try:
            gc_hm, shap_hm = calculate_raw_heatmaps(
                model, shap_explainer, img_tensor, pred_idx, target_layer, device
            )
            sham_hm = calculate_sham(gc_hm, shap_hm, alpha=args.alpha)
            
            heatmaps = {
                'gradcam': normalize_heatmap(gc_hm),
                'shap': normalize_heatmap(shap_hm),
                'sham': sham_hm
            }
            
            for m in methods:
                hm = heatmaps[m]
                
                # Faithfulness
                faith = compute_faithfulness(model, img_tensor, hm, pred_idx, pred_logit)
                
                # Fidelity
                d_hm = hm.copy()
                if m == 'sham': # Denoise SHAM for evaluation stability
                    d_hm[d_hm < 0.1 * d_hm.max()] = 0
                score_fid, dec_fid = compute_fidelity(model, img_tensor, d_hm, pred_idx, pred_prob, device)
                
                results.append({
                    'image': Path(img_path).name,
                    'class': cls_name,
                    'method': m,
                    'faithfulness': faith,
                    'score_fidelity': score_fid,
                    'decision_fidelity': dec_fid
                })
                
        except Exception as e:
            print(f"Error processing {img_path}: {e}")
            continue
            
    # Save Results
    if not results:
        print("[WARNING] No results generated (check confidence thresholds or data paths)")
        return

    df = pd.DataFrame(results)
    df.to_csv(output_dir / "full_results.csv", index=False)
    
    # Calculate Summary
    summary = df.groupby('method')[['faithfulness', 'score_fidelity', 'decision_fidelity']].agg(['mean', 'std'])
    print("\n=== Evaluation Summary ===")
    print(summary)
    summary.to_csv(output_dir / "summary_metrics.csv")
    
    # Generate Plots
    plot_metrics_summary(df, output_dir)
    print(f"\n[INFO] Results saved to {output_dir}")

if __name__ == "__main__":
    main()
