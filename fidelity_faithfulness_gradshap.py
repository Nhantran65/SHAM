"""
Faithfulness and Fidelity Metrics Implementation for Grad-SHAP (ADVANCED VERSION)
Based on XAI evaluation methodology for stroke CT classification

This script evaluates Grad-SHAP explanations using three key metrics with maximum stability:

1. Faithfulness (Faithfulness Correlation): 
   Measures correlation between attribution scores and actual model output 
   changes when features are perturbed. Uses stratified sampling and blur baseline.

2. Score Fidelity (AUC): 
   Measures the Area Under Curve (AUC) of how well top-k important pixels preserve 
   the model's prediction probability. Uses soft masking and blur baseline.

3. Decision Fidelity (AUC): 
   Measures the Area Under Curve (AUC) of how well top-k important pixels preserve 
   the model's class prediction. Uses soft masking and blur baseline.
"""

import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import argparse
import gc
from scipy.stats import pearsonr, spearmanr

import torch
import torch.nn as nn
import timm
from torch.utils.data import DataLoader
import shap
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
import torchvision.transforms.functional as F

from data_loader import StrokeCTDataset


# ============================================================================
# HELPER FUNCTIONS - MODEL AND DATA LOADING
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


def initialize_shap_explainer(model, train_loader, device):
    """Initialize SHAP GradientExplainer with background data."""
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
    
    return shap_explainer


# ============================================================================
# HELPER FUNCTIONS FOR HEATMAP COMPUTATION
# ============================================================================

def compute_gradcam_heatmap(model, image_tensor, class_idx, device, target_layer):
    """Compute Grad-CAM heatmap for a single image."""
    model.eval()
    try:
        cam = GradCAM(model=model, target_layers=[target_layer])
        with torch.enable_grad():
            grayscale_cam = cam(
                input_tensor=image_tensor,
                targets=[ClassifierOutputTarget(class_idx)]
            )
        return grayscale_cam[0, :].astype(np.float32)
    except Exception as e:
        print(f"[WARNING] Grad-CAM failed: {e}")
        return np.zeros((224, 224), dtype=np.float32)


def compute_shap_heatmap(explainer, model, image_tensor: torch.Tensor, class_idx: int, device: torch.device) -> np.ndarray:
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


def compute_gradshap_heatmap(grad_cam_heatmap, shap_heatmap, alpha=0.5):
    """
    Combine Grad-CAM and SHAP heatmaps using weighted average.
    Matches the implementation from evaluate_grad_shap.py
    """
    # Normalize Grad-CAM
    gc_min = grad_cam_heatmap.min()
    gc_max = grad_cam_heatmap.max()
    if gc_max - gc_min > 1e-6:
        gc_norm = (grad_cam_heatmap - gc_min) / (gc_max - gc_min)
    else:
        gc_norm = np.zeros_like(grad_cam_heatmap)
    
    shap_positive = np.maximum(shap_heatmap, 0)
    
    shap_min = shap_positive.min()
    shap_max = shap_positive.max()
    if shap_max - shap_min > 1e-6:
        s_norm = (shap_positive - shap_min) / (shap_max - shap_min)
    else:
        s_norm = np.zeros_like(shap_positive)
    
    # Combine
    grad_shap = alpha * gc_norm + (1 - alpha) * s_norm
    grad_shap = np.power(grad_shap, 0.9)
    
    return grad_shap


def get_predicted_class(model, image_tensor, device):
    """Get predicted class index and probabilities."""
    model.eval()
    with torch.no_grad():
        outputs = model(image_tensor)
        probs = torch.softmax(outputs, dim=1)
        pred_class = torch.argmax(probs, dim=1).item()
    return pred_class, probs.cpu().numpy()[0]


# ============================================================================
# FAITHFULNESS METRIC (Faithfulness Correlation)
# ============================================================================

def compute_faithfulness_correlation(model, explainer, image_tensor, target_layer, device, 
                                     eval_label='all', num_iterations=200, subset_sizes=[0.1, 0.2, 0.3, 0.4, 0.5], alpha=0.5):
    """
    Compute Faithfulness Correlation metric for Grad-SHAP (V3 ULTIMATE).
    IMPROVEMENTS:
    1. Patch-based Perturbation (Grid sampling)
    2. Logit-based evaluation (more sensitive than softmax)
    3. Spearman Rank Correlation (more stable than Pearson)
    """
    model.eval()
    
    # Get predicted class for this image
    pred_class, _ = get_predicted_class(model, image_tensor, device)
    
    # Get original Logit (before Softmax) for the predicted class
    with torch.no_grad():
        original_output = model(image_tensor)
        original_logit = original_output[0, pred_class].item()
    
    # Compute Grad-SHAP heatmap
    gc_heatmap = compute_gradcam_heatmap(model, image_tensor, pred_class, device, target_layer)
    shap_heatmap = compute_shap_heatmap(explainer, model, image_tensor, pred_class, device)
    gs_heatmap = compute_gradshap_heatmap(gc_heatmap, shap_heatmap, alpha=alpha)
    
    attribution_sums = []
    logit_diffs = []
    
    # --- GRID SETTINGS ---
    img_size = 224
    if eval_label in ['stroke', '1']:
        grid_size = 14
    elif eval_label in ['normal', '0']:
        grid_size = 7
    patch_size = img_size // grid_size # 16x16 pixels per patch
    num_patches = grid_size * grid_size # 196 patches total
    print(f"[INFO] Grid size: {grid_size}")
    print(f"[INFO] Patch size: {patch_size}")
    print(f"[INFO] Number of patches: {num_patches}")
    
    # --- STRATIFIED SAMPLING ---
    iterations_per_size = num_iterations // len(subset_sizes)
    all_ratios = []
    for size in subset_sizes:
        all_ratios.extend([size] * iterations_per_size)
    remainder = num_iterations % len(subset_sizes)
    if remainder > 0:
        all_ratios.extend(random.sample(subset_sizes, remainder))
    random.shuffle(all_ratios)
    
    # Create blur baseline
    blurred_image = F.gaussian_blur(image_tensor, kernel_size=(21, 21), sigma=(7.0, 7.0))
    
    # Sample random patch subsets
    for iteration in range(num_iterations):
        subset_ratio = all_ratios[iteration]
        num_patches_to_perturb = int(num_patches * subset_ratio)
        
        # Select random patch indices
        patch_indices = np.random.choice(num_patches, size=num_patches_to_perturb, replace=False)
        
        perturbed_tensor = image_tensor.clone()
        gs_sum = 0
        
        for idx in patch_indices:
            # Convert patch index to coordinates
            r = idx // grid_size
            c = idx % grid_size
            
            # Pixel range
            r_start, r_end = r * patch_size, (r + 1) * patch_size
            c_start, c_end = c * patch_size, (c + 1) * patch_size
            
            # Apply blur to patch
            perturbed_tensor[0, :, r_start:r_end, c_start:c_end] = blurred_image[0, :, r_start:r_end, c_start:c_end]
            
            # Sum attribution for this patch
            gs_sum += gs_heatmap[r_start:r_end, c_start:c_end].sum()
        
        # Get perturbed prediction (Logit)
        with torch.no_grad():
            perturbed_output = model(perturbed_tensor)
            perturbed_logit = perturbed_output[0, pred_class].item()
        
        # Calculate logit difference
        logit_diff = original_logit - perturbed_logit
        
        attribution_sums.append(gs_sum)
        logit_diffs.append(logit_diff)
    
    # Compute Spearman correlation (more robust to non-linear relationships)
    if len(attribution_sums) > 1 and np.std(attribution_sums) > 1e-6 and np.std(logit_diffs) > 1e-6:
        corr, p_value = spearmanr(attribution_sums, logit_diffs)
        return {'correlation': corr, 'p_value': p_value}
    else:
        return {'correlation': 0.0, 'p_value': 1.0}


# ============================================================================
# FIDELITY METRICS (Score and Decision Fidelity)
# ============================================================================

def compute_fidelity_metrics(model, explainer, image_tensor, target_layer, device, 
                             eval_label='all',
                             top_k_percentiles=[5, 10, 15, 20, 25, 30, 35, 40, 45, 50], alpha=0.5):
    """
    Compute Score Fidelity and Decision Fidelity metrics for Grad-SHAP only.
    Uses AUC, SOFT MASKING, and BLUR BASELINE (Advanced Step 1 & 2).
    """
    model.eval()
    
    # Get predicted class and original probabilities
    pred_class, original_probs = get_predicted_class(model, image_tensor, device)
    original_prob_target = original_probs[pred_class]
    
    # Compute Grad-SHAP heatmap only
    gc_heatmap = compute_gradcam_heatmap(model, image_tensor, pred_class, device, target_layer)
    shap_heatmap = compute_shap_heatmap(explainer, model, image_tensor, pred_class, device)
    gs_heatmap = compute_gradshap_heatmap(gc_heatmap, shap_heatmap, alpha=alpha)
    
    # --- ADVANCED STEP 3: ATTRIBUTION DENOISING ---
    # Apply denoising based on label: 10% for stroke, 0% for normal to maintain stability
    if eval_label in ['stroke', '1']:
        gs_heatmap[gs_heatmap < 0.1 * gs_heatmap.max()] = 0
    elif eval_label in ['normal', '0']:
        # No denoising for Normal class to preserve distributed features
        pass
    else:
        # Default 10% for 'all' or others
        gs_heatmap[gs_heatmap < 0.1 * gs_heatmap.max()] = 0
    
    # Pre-calculate blurred image for baseline
    blurred_image = F.gaussian_blur(image_tensor, kernel_size=(21, 21), sigma=(7.0, 7.0))
    
    score_fidelity_list = []
    decision_fidelity_list = []
    
    # Test each percentile
    for percentile in top_k_percentiles:
        # Get threshold for top-k percentile
        threshold = np.percentile(gs_heatmap, 100 - percentile)
        
        # Create mask: keep only top-k important pixels
        mask = (gs_heatmap >= threshold).astype(np.float32)
        mask_tensor = torch.from_numpy(mask).unsqueeze(0).unsqueeze(0).to(device)
        
        # --- ADVANCED STEP 1: SOFT MASKING ---
        # Blur the mask to avoid sharp edges that confuse the CNN
        soft_mask = F.gaussian_blur(mask_tensor, kernel_size=(11, 11), sigma=(1.5, 1.5))
        soft_mask = soft_mask.expand(1, 3, 224, 224)
        
        # --- ADVANCED STEP 2: BLUR BASELINE ---
        # Combine original image (important regions) with blurred image (masked regions)
        masked_tensor = image_tensor * soft_mask + blurred_image * (1.0 - soft_mask)
        
        # Get prediction on masked image
        with torch.no_grad():
            masked_output = model(masked_tensor)
            masked_probs = torch.softmax(masked_output, dim=1).cpu().numpy()[0]
            masked_class = np.argmax(masked_probs)
        
        # Score Fidelity: 1 - |P_original - P_masked|
        score_fid = 1.0 - abs(original_prob_target - masked_probs[pred_class])
        
        # Decision Fidelity: 1 if predictions match, 0 otherwise
        decision_fid = 1.0 if masked_class == pred_class else 0.0
        
        score_fidelity_list.append(score_fid)
        decision_fidelity_list.append(decision_fid)
    
    # --- CALCULATE AUC USING TRAPEZOIDAL RULE ---
    # x values are the fraction of pixels kept [0.05, 0.1, ..., 0.5]
    x = np.array(top_k_percentiles) / 100.0
    
    # Normalize AUC by the range of x to keep it in [0, 1] range
    x_range = x[-1] - x[0]
    score_auc = np.trapezoid(score_fidelity_list, x) / x_range if x_range > 0 else score_fidelity_list[0]
    decision_auc = np.trapezoid(decision_fidelity_list, x) / x_range if x_range > 0 else decision_fidelity_list[0]
    
    return {
        'score_fidelity': score_auc,
        'score_fidelity_std': np.std(score_fidelity_list),
        'decision_fidelity': decision_auc,
        'decision_fidelity_std': np.std(decision_fidelity_list)
    }


# ============================================================================
# VISUALIZATION FUNCTIONS
# ============================================================================

def plot_metric_bar(metric_name, mean_value, std_value, output_path):
    """Create bar plot for a single Grad-SHAP metric."""
    fig, ax = plt.subplots(figsize=(8, 6))
    
    bar = ax.bar(['Grad-SHAP'], [mean_value], yerr=[std_value], capsize=10, 
                 color='#2ecc71', alpha=0.8, edgecolor='black', linewidth=2, width=0.5)
    
    # Add value label on bar
    height = bar[0].get_height()
    ax.text(0, height, f'{mean_value:.4f}',
           ha='center', va='bottom', fontweight='bold', fontsize=12)
    
    title_suffix = " (AUC)" if "fidelity" in metric_name else ""
    ax.set_title(f'Grad-SHAP {metric_name.replace("_", " ").title()}{title_suffix}', 
                 fontsize=14, fontweight='bold')
    ax.set_ylabel(metric_name.replace('_', ' ').title(), fontsize=12, fontweight='bold')
    ax.set_ylim(-0.1, 1.1)
    ax.grid(axis='y', linestyle='--', alpha=0.5)
    ax.tick_params(labelsize=11)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    
    print(f"[INFO] {metric_name} plot saved: {output_path}")


def plot_all_metrics_summary(results_summary, output_path):
    """Create summary plot for all Grad-SHAP metrics."""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    metrics = ['faithfulness', 'score_fidelity', 'decision_fidelity']
    titles = ['Faithfulness\nCorrelation', 'Score\nFidelity (AUC)', 'Decision\nFidelity (AUC)']
    values = [
        results_summary['faithfulness_mean'],
        results_summary['score_fidelity_mean'],
        results_summary['decision_fidelity_mean']
    ]
    errors = [
        results_summary['faithfulness_std'],
        results_summary['score_fidelity_std'],
        results_summary['decision_fidelity_std']
    ]
    
    colors = ['#3498db', '#e74c3c', '#2ecc71']
    bars = ax.bar(titles, values, yerr=errors, capsize=10,
                 color=colors, alpha=0.8, edgecolor='black', linewidth=2)
    
    # Add value labels
    for bar, val in zip(bars, values):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
               f'{val:.3f}',
               ha='center', va='bottom', fontweight='bold', fontsize=11)
    
    ax.set_title('Grad-SHAP Evaluation Metrics Summary (Advanced)', fontsize=14, fontweight='bold')
    ax.set_ylabel('Score / AUC', fontsize=12, fontweight='bold')
    ax.set_ylim(-0.1, 1.1)
    ax.grid(axis='y', linestyle='--', alpha=0.4)
    ax.tick_params(labelsize=11)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    
    print(f"[INFO] Summary plot saved: {output_path}")


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """
    Main execution function for evaluating Grad-SHAP using Faithfulness and Fidelity metrics.
    """
    parser = argparse.ArgumentParser(
        description='Faithfulness and Fidelity Metrics Evaluation for Grad-SHAP (Advanced)',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument('--model_name', type=str, required=True, 
                       help='Model architecture name (e.g., swinv2_tiny_window8_256)')
    parser.add_argument('--weights_path', type=str, required=True, 
                       help='Path to trained model weights (.pth file)')
    parser.add_argument('--data_path', type=str, required=True, 
                       help='Path to processed_data directory (for SHAP background)')
    parser.add_argument('--test_data_path', type=str, required=True, 
                       help='Path to External_Test directory')
    parser.add_argument('--num_images', type=int, default=50, 
                       help='Number of test images to evaluate')
    parser.add_argument('--eval_label', type=str, default='all', choices=['all', 'stroke', 'normal', '0', '1'],
                       help='Which label to evaluate: "all", "stroke"/"1" (Stroke only), "normal"/"0" (Normal only)')
    parser.add_argument('--output_dir', type=str, default='./fidelity_faithfulness_eval_normal/',
                       help='Output directory for results and visualizations')
    parser.add_argument('--faithfulness_iterations', type=int, default=200, 
                       help='Number of random subset iterations for faithfulness metric')
    parser.add_argument('--min_confidence', type=float, default=0.6,
                       help='Minimum model confidence to include an image in evaluation')
    parser.add_argument('--alpha', type=float, default=0.5,
                       help='Alpha blending parameter for Grad-SHAP (alpha*GradCAM + (1-alpha)*SHAP)')
    
    args = parser.parse_args()
    
    # Determine target label
    target_label = None
    if args.eval_label in ['stroke', '1']:
        target_label = 1
        label_name = 'Stroke'
    elif args.eval_label in ['normal', '0']:
        target_label = 0
        label_name = 'Normal'
    else:
        label_name = 'All'
    
    print(f"\n{'='*80}")
    print(f"Grad-SHAP Faithfulness and Fidelity Metrics Evaluation (V3 ULTIMATE)")
    print(f"{'='*80}\n")
    print(f"Model: {args.model_name}")
    print(f"Evaluating Label: {label_name}")
    print(f"Number of Images: {args.num_images}")
    print(f"Alpha: {args.alpha}")
    print(f"Faithfulness Iterations: {args.faithfulness_iterations}")
    print(f"Output Directory: {args.output_dir}\n")
    
    output_path = Path(args.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # ========================================================================
    # STEP 1: Load model and data
    # ========================================================================
    print("\n[STEP 1] Loading model and data...")
    model, train_loader, test_loader, device, test_image_ids = load_model_and_data(args)
    
    # ========================================================================
    # STEP 2: Initialize SHAP explainer
    # ========================================================================
    shap_explainer = initialize_shap_explainer(model, train_loader, device)
    
    # Get target layer for Grad-CAM
    target_layer = model.stages[-1].blocks[-1]
    
    # ========================================================================
    # STEP 3: Compute metrics for each test image
    # ========================================================================
    print(f"\n[STEP 3] Computing Grad-SHAP metrics on {args.num_images} {label_name} images...")
    
    all_faithfulness_results = []
    all_score_fidelity_results = []
    all_decision_fidelity_results = []
    
    processed_count = 0
    skipped_count = 0
    skipped_low_conf = 0
    
    for batch_idx, (images, labels) in enumerate(test_loader):
        if processed_count >= args.num_images:
            break
        
        # Filter by label if specified
        current_label = labels[0].item()
        if target_label is not None and current_label != target_label:
            skipped_count += 1
            continue
        
        images = images.to(device)
        
        # Check model confidence before processing
        pred_class, probs = get_predicted_class(model, images, device)
        
        # Calculate confidence based on label group
        if label_name == 'Stroke':
            confidence = probs[1] + probs[2] # Sum of Bleeding and Ischemia
        else:
            confidence = probs[0]
            
        if confidence < args.min_confidence:
            print(f"  [SKIP] Confidence too low: {confidence:.4f} < {args.min_confidence}")
            skipped_low_conf += 1
            continue
            
        label_str = 'Normal' if current_label == 0 else 'Stroke'
        print(f"\n[{processed_count + 1}/{args.num_images}] Processing {label_str} image (ID: {test_image_ids[batch_idx]})...")
        
        try:
            # Compute Faithfulness
            print("  Computing Faithfulness Correlation...")
            faithfulness = compute_faithfulness_correlation(
                model, shap_explainer, images, target_layer, device,
                eval_label=args.eval_label,
                num_iterations=args.faithfulness_iterations,
                alpha=args.alpha
            )
            all_faithfulness_results.append(faithfulness['correlation'])
            
            # Compute Fidelity
            print("  Computing Fidelity Metrics (AUC)...")
            fidelity = compute_fidelity_metrics(
                model, shap_explainer, images, target_layer, device,
                eval_label=args.eval_label,
                alpha=args.alpha
            )
            all_score_fidelity_results.append(fidelity['score_fidelity'])
            all_decision_fidelity_results.append(fidelity['decision_fidelity'])
            
            print(f"  ✅ Faithfulness: {faithfulness['correlation']:.4f}")
            print(f"  ✅ Score Fidelity (AUC): {fidelity['score_fidelity']:.4f}")
            print(f"  ✅ Decision Fidelity (AUC): {fidelity['decision_fidelity']:.4f}")
            
            processed_count += 1
            gc.collect()
        
        except Exception as e:
            print(f"  ⚠️ Error processing image: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    # ========================================================================
    # STEP 4: Aggregate results and save
    # ========================================================================
    print(f"\n{'='*80}")
    print(f"Evaluation Complete - Aggregating Results")
    print(f"{'='*80}")
    print(f"[INFO] Processed {processed_count} {label_name} images")
    print(f"[INFO] Skipped: {skipped_count} (Different Label) | {skipped_low_conf} (Low Confidence)")
    print()
    
    results_summary = {
        'faithfulness_mean': np.mean(all_faithfulness_results),
        'faithfulness_std': np.std(all_faithfulness_results),
        'score_fidelity_mean': np.mean(all_score_fidelity_results),
        'score_fidelity_std': np.std(all_score_fidelity_results),
        'decision_fidelity_mean': np.mean(all_decision_fidelity_results),
        'decision_fidelity_std': np.std(all_decision_fidelity_results)
    }
    
    # Create DataFrame
    df_results = pd.DataFrame({
        'Grad-SHAP_Advanced': results_summary
    }).T
    
    # Save to CSV
    csv_path = output_path / 'fidelity_faithfulness_results_advanced.csv'
    df_results.to_csv(csv_path)
    print(f"[INFO] Results saved to: {csv_path}\n")
    print(df_results)
    print()
    
    # Save detailed summary
    summary_text = f"""
{'='*80}
Grad-SHAP Faithfulness and Fidelity Evaluation Results (V3 ULTIMATE)
{'='*80}

Model: {args.model_name}
Evaluated Label: {label_name}
Alpha: {args.alpha}
Number of Images Evaluated: {processed_count}

V3 ULTIMATE IMPROVEMENTS:
1. Patch-based Perturbation (14x14 grid) - Better feature removal
2. Logit-based Evaluation - Higher sensitivity than probabilities
3. Spearman Rank Correlation - More stable and robust to outliers
4. Stratified Sampling (even iteration distribution)
5. Soft Masking & Blur Baseline (Advanced Step 1 & 2)
6. Attribution Denoising (removing low-intensity noise)
7. Increased Faithfulness iterations (200)

{'='*80}
FAITHFULNESS CORRELATION (SPEARMAN)
{'='*80}
Metric Value: {results_summary['faithfulness_mean']:.4f} ± {results_summary['faithfulness_std']:.4f}

Interpretation: Measures rank correlation between patch importance and model 
logit changes. Higher values and lower std indicate a more stable and 
faithful explanation.

{'='*80}
SCORE FIDELITY (AUC)
{'='*80}
Metric Value: {results_summary['score_fidelity_mean']:.4f} ± {results_summary['score_fidelity_std']:.4f}

Interpretation: Measures Area Under Curve of how well top-k important pixels 
preserve the model's prediction probability. Higher AUC indicates better 
preservation of the original prediction confidence across all percentiles.

{'='*80}
DECISION FIDELITY (AUC)
{'='*80}
Metric Value: {results_summary['decision_fidelity_mean']:.4f} ± {results_summary['decision_fidelity_std']:.4f}

Interpretation: Measures Area Under Curve of how well top-k important pixels 
preserve the model's class prediction. Higher AUC indicates more consistent 
correct identification of decision-critical pixels.

{'='*80}
"""
    
    summary_file = output_path / 'evaluation_summary_advanced.txt'
    with open(summary_file, 'w') as f:
        f.write(summary_text)
    print(summary_text)
    print(f"[INFO] Summary saved to: {summary_file}")
    
    # ========================================================================
    # STEP 5: Generate visualizations
    # ========================================================================
    print("\n[STEP 5] Generating visualizations...")
    
    # Individual metric plots
    plot_metric_bar('faithfulness', 
                   results_summary['faithfulness_mean'],
                   results_summary['faithfulness_std'],
                   output_path / 'faithfulness_bar_advanced.png')
    
    plot_metric_bar('score_fidelity', 
                   results_summary['score_fidelity_mean'],
                   results_summary['score_fidelity_std'],
                   output_path / 'score_fidelity_bar_advanced.png')
    
    plot_metric_bar('decision_fidelity', 
                   results_summary['decision_fidelity_mean'],
                   results_summary['decision_fidelity_std'],
                   output_path / 'decision_fidelity_bar_advanced.png')
    
    # Summary plot with all metrics
    plot_all_metrics_summary(results_summary, 
                            output_path / 'all_metrics_summary_advanced.png')
    
    print(f"\n{'='*80}")
    print(f"All outputs saved to: {args.output_dir}")
    print(f"{'='*80}\n")


if __name__ == '__main__':
    main()
