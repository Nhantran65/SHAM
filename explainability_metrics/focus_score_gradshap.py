"""
Grad-SHAP Focus Score Implementation for Binary Classification (Normal vs Stroke)
Based on the pipeline from evaluation_process.ipynb
"""

import os
import cv2
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from pathlib import Path
from typing import Dict, List, Tuple
import argparse
import gc

import torch
import torch.nn as nn
import timm
from torch.utils.data import DataLoader
import shap
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from data_loader import StrokeCTDataset


# ============================================================================
# HELPER FUNCTIONS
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
    
    return model, train_loader, test_loader, device, test_image_ids, transform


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


def build_image_dict(test_data_path, model, device):
    """
    Build dictionary mapping class (0=Normal, 1=Stroke) to image paths.
    Maps 3-class model predictions to binary classification:
    - Class 0 (Normal) -> 0 (Normal)
    - Class 1 (Bleeding) -> 1 (Stroke)
    - Class 2 (Ischemia) -> 1 (Stroke)
    """
    image_dict = {0: [], 1: []}  # 0: Normal, 1: Stroke
    
    test_png_dir = Path(test_data_path) / 'PNG'
    labels_csv = Path(test_data_path) / 'labels.csv'
    
    if labels_csv.exists():
        df = pd.read_csv(labels_csv)
        for _, row in df.iterrows():
            image_id = str(row['image_id'])
            stroke_label = int(row['Stroke'])  # 0=Normal, 1=Stroke
            image_path = test_png_dir / f"{image_id}.png"
            
            if image_path.exists():
                image_dict[stroke_label].append(str(image_path))
    
    print(f"[INFO] Found {len(image_dict[0])} Normal images")
    print(f"[INFO] Found {len(image_dict[1])} Stroke images")
    
    return image_dict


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
    """Combine Grad-CAM and SHAP heatmaps using weighted average."""
    # Normalize both heatmaps
    gc_min = grad_cam_heatmap.min()
    gc_max = grad_cam_heatmap.max()
    if gc_max - gc_min > 1e-6:
        gc_norm = (grad_cam_heatmap - gc_min) / (gc_max - gc_min)
    else:
        gc_norm = np.zeros_like(grad_cam_heatmap)
    
    # Use positive SHAP values only (clip negative to 0)
    shap_positive = np.maximum(shap_heatmap, 0)
    s_min = shap_positive.min()
    s_max = shap_positive.max()
    if s_max - s_min > 1e-6:
        s_norm = (shap_positive - s_min) / (s_max - s_min)
    else:
        s_norm = np.zeros_like(shap_positive)

    # Use absolute SHAP values to preserve magnitude information
    # shap_magnitude = np.abs(shap_heatmap)
    
    # # Apply symmetric normalization (same strategy as Grad-CAM for fair comparison)
    # shap_min = shap_magnitude.min()
    # shap_max = shap_magnitude.max()
    # if shap_max - shap_min > 1e-6:
    #     s_norm = (shap_magnitude - shap_min) / (shap_max - shap_min)
    # else:
    #     s_norm = np.zeros_like(shap_magnitude)
    
    # Combine
    grad_shap = alpha * gc_norm + (1 - alpha) * s_norm
    grad_shap = np.power(grad_shap, 0.9)
    
    return grad_shap


# ============================================================================
# MOSAIC & FOCUS SCORE FUNCTIONS
# ============================================================================

def create_mosaic_2x2(target_class, image_dict, transform, device):
    """
    Create a 2×2 mosaic:
    - Top-left (TL) & Bottom-right (BR): target class
    - Top-right (TR) & Bottom-left (BL): other class
    
    Returns:
    --------
    mosaic_img: (448, 448, 3) numpy array
    image_tensors: list of 4 image tensors (TL, TR, BL, BR)
    pos_idx: indices of positive patches [0, 3]
    neg_idx: indices of negative patches [1, 2]
    """
    # Sample 2 images from target class
    pos_img_paths = random.sample(image_dict[target_class], 2)
    
    # Sample 2 images from other class
    other_class = 1 - target_class
    neg_img_paths = random.sample(image_dict[other_class], 2)
    
    # Arrange: [pos0, neg0, neg1, pos1] = [TL, TR, BL, BR]
    img_paths = [pos_img_paths[0], neg_img_paths[0], neg_img_paths[1], pos_img_paths[1]]
    
    images = []
    image_tensors = []
    
    for img_path in img_paths:
        # Load image
        img_cv2 = cv2.imread(img_path)
        img_cv2 = cv2.cvtColor(img_cv2, cv2.COLOR_BGR2RGB)
        img_resized = cv2.resize(img_cv2, (224, 224))
        images.append(img_resized)
        
        # Convert to tensor
        pil_img = Image.fromarray(img_resized)
        tensor = transform(pil_img).unsqueeze(0).to(device)
        image_tensors.append(tensor)
    
    # Create 2×2 mosaic
    top = np.concatenate((images[0], images[1]), axis=1)
    bottom = np.concatenate((images[2], images[3]), axis=1)
    mosaic = np.concatenate((top, bottom), axis=0)
    
    return mosaic, image_tensors, [0, 3], [1, 2]  # pos_idx=[TL, BR], neg_idx=[TR, BL]


def compute_focus_score_gradshap(image_tensors, pos_idx, neg_idx, target_class, 
                                  model, device, shap_explainer, target_layer, alpha=0.5):
    """
    Compute Focus Score using Grad-SHAP heatmap.
    
    Focus Score = (FI_positive) / (FI_positive + FI_negative)
    where FI = sum of Grad-SHAP heatmap values in each patch
    
    FIXED: Use consistent model class for all images in the mosaic:
    - target_class=0 (Normal): Use model class 0 (Normal)
    - target_class=1 (Stroke): Use class with highest average stroke probability
    """
    heatmaps = []
    fi_values = []
    
    # Determine consistent model class for all images in this mosaic
    if target_class == 0:
        model_class = 0  # Normal
    else:
        # For Stroke: predict all images first, then choose dominant stroke class
        bleeding_sum = 0.0
        ischemia_sum = 0.0
        
        for img_tensor in image_tensors:
            with torch.no_grad():
                outputs = model(img_tensor)
                probs = torch.softmax(outputs, dim=1)
                bleeding_sum += probs[0, 1].item()
                ischemia_sum += probs[0, 2].item()
        
        # Use the stroke class with higher average probability across all images
        model_class = 2 if ischemia_sum > bleeding_sum else 1
        print(f"  [DEBUG] Stroke mosaic using model class {model_class} (avg probs: B={bleeding_sum/4:.3f}, I={ischemia_sum/4:.3f})")
    
    # Compute heatmaps for all 4 images using consistent model class
    for img_tensor in image_tensors:
        # Grad-CAM
        gc_heatmap = compute_gradcam_heatmap(model, img_tensor, model_class, device, target_layer)
        
        # SHAP
        shap_heatmap = compute_shap_heatmap(shap_explainer, model, img_tensor, model_class, device)
        
        # Grad-SHAP
        gs_heatmap = compute_gradshap_heatmap(gc_heatmap, shap_heatmap, alpha=alpha)
        
        heatmaps.append(gs_heatmap)
        fi_values.append(np.sum(gs_heatmap))
    
    # Calculate Focus Score
    TP = sum(fi_values[i] for i in pos_idx)
    TN = sum(fi_values[i] for i in neg_idx)
    focus_score = TP / (TP + TN) if (TP + TN) > 0 else 0.0
    
    print(f"  [DEBUG] FI values: {[f'{fi:.2f}' for fi in fi_values]}, TP={TP:.2f}, TN={TN:.2f}, Focus={focus_score:.4f}")
    
    return focus_score, heatmaps, fi_values


# ============================================================================
# VISUALIZATION FUNCTIONS
# ============================================================================

def visualize_focus_score_example(mosaic_img, heatmaps, fi_values, focus_score, pos_idx, 
                                   target_class, output_path=None):
    """
    Visualize the 2×2 mosaic with Grad-SHAP heatmaps and focus score formula.
    """
    class_names = ['Normal', 'Stroke']
    
    fig, axs = plt.subplots(2, 3, figsize=(15, 10))
    axs = axs.flatten()
    
    # [0] Original mosaic
    axs[0].imshow(mosaic_img)
    axs[0].set_title(f'2×2 Mosaic ({class_names[target_class]})', fontsize=14, fontweight='bold')
    axs[0].axis('off')
    
    # [1-4] Grad-SHAP heatmaps for each patch
    patch_names = ['TL (Pos)', 'TR (Neg)', 'BL (Neg)', 'BR (Pos)']
    for i, (hm, fi_val, name) in enumerate(zip(heatmaps, fi_values, patch_names)):
        axs[i + 1].imshow(hm, cmap='viridis')
        axs[i + 1].set_title(f'{name}\nFI = {fi_val:.2f}', fontsize=12, fontweight='bold')
        axs[i + 1].axis('off')
    
    # [5] Formula
    axs[5].axis('off')
    fi_str = f"{fi_values[0]:.1f} + {fi_values[3]:.1f}"
    total_str = " + ".join([f"{v:.1f}" for v in fi_values])
    formula_text = f"""Focus Score (Grad-SHAP)
= (FI[TL] + FI[BR]) / (Total FI)
= ({fi_str}) / ({total_str})
= {focus_score:.4f}

TP (Positive) = {fi_values[0]:.2f} + {fi_values[3]:.2f} = {sum(fi_values[i] for i in pos_idx):.2f}
TN (Negative) = {fi_values[1]:.2f} + {fi_values[2]:.2f} = {sum(fi_values[i] for i in [1, 2]):.2f}"""
    
    axs[5].text(0.05, 0.5, formula_text, fontsize=11, family='monospace',
               verticalalignment='center', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"[INFO] Visualization saved: {output_path}")
    
    plt.close(fig)


def plot_focus_score_boxplot(focus_scores_per_class, output_path=None):
    """Plot boxplot of focus scores for both classes."""
    fig, ax = plt.subplots(figsize=(12, 7))
    
    class_names = list(focus_scores_per_class.keys())
    score_values = [
        focus_scores_per_class[c]["focus_scores"]
        for c in class_names
    ]
    
    bp = ax.boxplot(
        score_values,
        labels=class_names,
        patch_artist=True,
        boxprops=dict(facecolor='lightblue', color='black'),
        medianprops=dict(color='red', linewidth=2.5),
        whiskerprops=dict(color='gray', linewidth=1.5),
        capprops=dict(color='gray', linewidth=1.5),
        flierprops=dict(marker='o', markerfacecolor='red', markersize=6, alpha=0.5)
    )
    
    ax.set_title("Grad-SHAP Focus Score Distribution Across Classes", fontsize=16, fontweight='bold')
    ax.set_ylabel("Focus Score", fontsize=14, fontweight='bold')
    ax.set_xlabel("Class", fontsize=14, fontweight='bold')
    ax.grid(True, linestyle='--', alpha=0.5)
    ax.set_ylim(0, 1.05)
    ax.tick_params(labelsize=12)
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"[INFO] Boxplot saved: {output_path}")
    
    plt.close(fig)


def plot_focus_score_barplot(focus_scores_per_class, output_path=None):
    """Plot bar plot of mean focus scores."""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    class_names = list(focus_scores_per_class.keys())
    means = [focus_scores_per_class[c]["mean_focus_score"] for c in class_names]
    stds = [focus_scores_per_class[c]["std_dev"] for c in class_names]
    
    bars = ax.bar(class_names, means, yerr=stds, capsize=10, 
                  color=['skyblue', 'lightcoral'], alpha=0.8, edgecolor='black', linewidth=2)
    
    # Add value labels on bars
    for bar, mean in zip(bars, means):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
               f'{mean:.4f}',
               ha='center', va='bottom', fontweight='bold', fontsize=12)
    
    ax.set_title("Mean Grad-SHAP Focus Score per Class", fontsize=14, fontweight='bold')
    ax.set_ylabel("Focus Score", fontsize=12, fontweight='bold')
    ax.set_ylim(0, 1.0)
    ax.grid(axis='y', linestyle='--', alpha=0.5)
    ax.tick_params(labelsize=11)
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"[INFO] Barplot saved: {output_path}")
    
    plt.close(fig)


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description='Grad-SHAP Focus Score Evaluation')
    parser.add_argument('--model_name', type=str, required=True, help='Model architecture name')
    parser.add_argument('--weights_path', type=str, required=True, help='Path to model weights')
    parser.add_argument('--data_path', type=str, required=True, help='Path to processed_data')
    parser.add_argument('--test_data_path', type=str, required=True, help='Path to External_Test')
    parser.add_argument('--num_mosaics', type=int, default=50, help='Number of mosaics per class')
    parser.add_argument('--output_dir', type=str, default='./focus_score_grad_shap_eval/')
    parser.add_argument('--alpha', type=float, default=0.5, help='Weight for Grad-CAM in Grad-SHAP')
    
    args = parser.parse_args()
    
    print(f"\n{'='*80}")
    print(f"Grad-SHAP Focus Score Evaluation")
    print(f"{'='*80}\n")
    print(f"Model: {args.model_name}")
    print(f"Output Directory: {args.output_dir}\n")
    
    output_path = Path(args.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Load model and data
    print("\n[STEP 1] Loading model and data...")
    model, train_loader, test_loader, device, test_image_ids, transform = load_model_and_data(args)
    
    # Initialize SHAP explainer
    shap_explainer = initialize_shap_explainer(model, train_loader, device)
    
    # Build image dictionary
    print("\n[STEP 3] Building image dictionary...")
    image_dict = build_image_dict(args.test_data_path, model, device)
    
    # Get target layer for Grad-CAM
    target_layer = model.stages[-1].blocks[-1]
    
    # Compute Focus Scores
    print(f"\n[STEP 4] Computing Focus Scores...")
    print(f"Target: {args.num_mosaics} mosaics per class\n")
    
    focus_scores_per_class = {}
    class_names = ['Normal', 'Stroke']
    
    for class_idx in [0, 1]:  # 0=Normal, 1=Stroke
        class_name = class_names[class_idx]
        print(f"⏳ Computing for class: {class_name}")
        
        scores = []
        for mosaic_num in range(args.num_mosaics):
            # Create mosaic
            mosaic_img, image_tensors, pos_idx, neg_idx = create_mosaic_2x2(
                class_idx, image_dict, transform, device
            )
            
            # Compute Focus Score using Grad-SHAP
            focus_score, _, _ = compute_focus_score_gradshap(
                image_tensors, pos_idx, neg_idx, class_idx,
                model, device, shap_explainer, target_layer, alpha=args.alpha
            )
            scores.append(focus_score)
            
            if (mosaic_num + 1) % 10 == 0:
                print(f"  [{mosaic_num + 1}/{args.num_mosaics}] Focus Score: {focus_score:.4f}")
            
            gc.collect()
        
        focus_scores_per_class[class_name] = {
            "focus_scores": scores,
            "mean_focus_score": np.mean(scores),
            "std_dev": np.std(scores),
            "min_score": np.min(scores),
            "max_score": np.max(scores)
        }
        
        print(f"✅ {class_name}: Mean={np.mean(scores):.4f} ± {np.std(scores):.4f}\n")
    
    print(f"{'='*80}")
    print(f"Evaluation Complete")
    print(f"{'='*80}\n")
    
    # Save results
    df_focus = pd.DataFrame(focus_scores_per_class).T
    df_focus.index.name = "Class"
    csv_path = output_path / "focus_scores_results.csv"
    df_focus.to_csv(csv_path)
    print(f"[INFO] Results saved to: {csv_path}\n")
    print(df_focus)
    print()
    
    # Generate visualizations
    print("\n[STEP 5] Generating visualizations...")
    
    # Boxplot
    boxplot_path = output_path / "focus_score_boxplot.png"
    plot_focus_score_boxplot(focus_scores_per_class, str(boxplot_path))
    
    # Barplot
    barplot_path = output_path / "focus_score_barplot.png"
    plot_focus_score_barplot(focus_scores_per_class, str(barplot_path))
    
    # Example visualizations
    print("\n[STEP 6] Generating example visualizations...")
    
    for class_idx in [0, 1]:
        class_name = class_names[class_idx]
        print(f"📊 Generating example mosaic for {class_name}...")
        
        # Create mosaic
        mosaic_img, image_tensors, pos_idx, neg_idx = create_mosaic_2x2(
            class_idx, image_dict, transform, device
        )
        
        # Compute Focus Score with heatmaps
        focus_score, heatmaps, fi_values = compute_focus_score_gradshap(
            image_tensors, pos_idx, neg_idx, class_idx,
            model, device, shap_explainer, target_layer, alpha=args.alpha
        )
        
        # Visualize
        viz_path = output_path / f"focus_score_example_{class_name.lower()}.png"
        visualize_focus_score_example(
            mosaic_img, heatmaps, fi_values, focus_score, pos_idx,
            class_idx, str(viz_path)
        )
        
        print(f"✅ Example saved: {viz_path}")
    
    print(f"\n{'='*80}")
    print(f"All outputs saved to: {args.output_dir}")
    print(f"{'='*80}\n")


if __name__ == '__main__':
    main()
