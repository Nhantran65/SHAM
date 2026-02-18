#!/usr/bin/env python3
"""
SHAM Focus Score Evaluation for BRISC2025

This script implements the Focus Score metric evaluation for investigating
model attention on mosaic images. It combines 4 images (2 targets, 2 non-targets)
into a single mosaic and measures how much attention falls on the target images.

Logic adapted for BRISC2025 (4 classes):
- Target Class (e.g., Glioma) vs Non-Target (e.g., Normal/No Tumor)
- Mosaic Layout:
    [Target] [Non-Target]
    [Non-Target] [Target]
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
import matplotlib.patches as patches
import matplotlib.gridspec as gridspec
from tqdm import tqdm
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision.transforms as transforms

# Add project root to path
sys.path.append(str(Path(__file__).resolve().parent.parent.parent.parent.parent))

# Import project modules
from src.core.model import load_model, get_target_layer
from src.core.sham import create_sham_explainer, calculate_raw_heatmaps, calculate_sham
from src.utils.io_utils import load_config, create_output_directory
from src.utils.preprocessing import get_default_transforms



def load_brisc_images(dataset_config):
    """Load all BRISC images grouped by class."""
    seg_path = Path(dataset_config['segmentation_path'])
    test_images_dir = seg_path / 'test' / 'images'
    
    classes = ['glioma', 'meningioma', 'pituitary', 'no_tumor']
    image_dict = {i: [] for i in range(len(classes))}
    print(f"[INFO] Loading images from: {test_images_dir}")
    
    count = 0
    for img_path in sorted(test_images_dir.glob('*.jpg')):
        fname = img_path.name
        
        found_class = False
        for idx, cls_name in enumerate(classes):
            if cls_name == 'no_tumor': continue
            
            code = cls_name[:2]
            if f"_{code}_" in fname:
                image_dict[idx].append(str(img_path))
                found_class = True
                count += 1
                break
    
    base_dir = seg_path.parent
    class_test_dir = base_dir / 'classification_task' / 'test' / 'no_tumor'
    
    if class_test_dir.exists():
        print(f"[INFO] Loading no_tumor images from: {class_test_dir}")
        for img_path in sorted(class_test_dir.glob('*.jpg')):
            image_dict[3].append(str(img_path))
    else:
        print(f"[WARNING] Classification task dir not found: {class_test_dir}")
        print("Cannot find no_tumor images for mosaic evaluation.")

    for idx, cls_name in enumerate(classes):
        print(f"  - {cls_name}: {len(image_dict[idx])} images")
        
    return image_dict, classes

def load_and_prepare_image(image_path, transform, device):
    """Load single image and convert to tensor."""
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Unable to read image: {image_path}")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, (224, 224))
    
    image_np = image.copy()
    tensor = transform(image).unsqueeze(0).to(device)
    return image_np, tensor



def create_mosaic(image_lines, transform, device):
    """
    Create a 2x2 mosaic image and corresponding tensor.
    image_lines: List of 4 image paths [TL, TR, BL, BR]
    """
    tiles = []
    tensors = []
    
    for path in image_lines:
        img_np, img_tensor = load_and_prepare_image(path, transform, device)
        tiles.append(img_np)
        tensors.append(img_tensor)
        
    top = np.concatenate((tiles[0], tiles[1]), axis=1)
    bottom = np.concatenate((tiles[2], tiles[3]), axis=1)
    mosaic_np = np.concatenate((top, bottom), axis=0)
    
    return mosaic_np, mosaic_np

def prepare_mosaic_tensor(mosaic_np, transform, device):
    """Convert 448x448 mosaic numpy array to tensor."""
    transform_norm = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    mosaic_pil = Image.fromarray(mosaic_np).resize((224, 224), Image.BILINEAR)
    mosaic_tensor = transform_norm(mosaic_pil).unsqueeze(0).to(device)
    
    return mosaic_tensor




def visualize_focus_score_flow(mosaic_img, full_heatmap, fi_values, focus_score, class_labels_layout, output_path, method_name):
    """
    Visualize similar to the old script: Mosaic -> Arrow -> Heatmap (with FI values) -> Arrow -> Equation
    """
    fig = plt.figure(figsize=(18, 5), dpi=300)
    gs = fig.add_gridspec(1, 5, width_ratios=[1, 0.15, 1, 0.15, 1.4], wspace=0.05)
    
    ax1 = fig.add_subplot(gs[0])
    ax1.imshow(mosaic_img)
    ax1.axis('off')
    
    ax1.text(112, -20, class_labels_layout[0], fontsize=13, ha='center', va='bottom', color='#333333')
    ax1.text(336, -20, class_labels_layout[1], fontsize=13, ha='center', va='bottom', color='#333333')
    ax1.text(112, 468, class_labels_layout[2], fontsize=13, ha='center', va='top', color='#333333')
    ax1.text(336, 468, class_labels_layout[3], fontsize=13, ha='center', va='top', color='#333333')

    ax_arr1 = fig.add_subplot(gs[1])
    ax_arr1.axis('off')
    arrow1 = patches.FancyArrowPatch((0.1, 0.5), (0.9, 0.5), transform=ax_arr1.transAxes,
                                     arrowstyle='simple,head_length=0.7,head_width=0.8,tail_width=0.3',
                                     facecolor='white', edgecolor='#2F4F4F', linewidth=1.5, mutation_scale=40)
    ax_arr1.add_patch(arrow1)

    ax2 = fig.add_subplot(gs[2])
    ax2.imshow(full_heatmap, cmap='viridis') 
    ax2.axis('off')
    
    ax2.text(20, 10, f"{fi_values[0]:.2f}", fontsize=13, ha='left', va='top', color='black', 
             bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.7, edgecolor='none'))
    ax2.text(204, 10, f"{fi_values[1]:.2f}", fontsize=13, ha='right', va='top', color='black',
             bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.7, edgecolor='none'))
    ax2.text(20, 214, f"{fi_values[2]:.2f}", fontsize=13, ha='left', va='bottom', color='black',
             bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.7, edgecolor='none'))
    ax2.text(204, 214, f"{fi_values[3]:.2f}", fontsize=13, ha='right', va='bottom', color='black',
             bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.7, edgecolor='none'))

    ax_arr2 = fig.add_subplot(gs[3])
    ax_arr2.axis('off')
    arrow2 = patches.FancyArrowPatch((0.1, 0.5), (0.9, 0.5), transform=ax_arr2.transAxes,
                                     arrowstyle='simple,head_length=0.7,head_width=0.8,tail_width=0.3',
                                     facecolor='white', edgecolor='#2F4F4F', linewidth=1.5, mutation_scale=40)
    ax_arr2.add_patch(arrow2)

    ax3 = fig.add_subplot(gs[4])
    ax3.axis('off')
    
    eq_text = (
        r"$\mathsf{Focus\ score}$" + "\n\n"
        r"$= \frac{" + f"{fi_values[0]:.2f} + {fi_values[3]:.2f}" + r"}{" + 
        f"{fi_values[0]:.2f} + {fi_values[1]:.2f} + {fi_values[2]:.2f} + {fi_values[3]:.2f}" + r"}$" + "\n\n"
        r"$= \mathbf{" + f"{focus_score:.3f}" + r"}$"
    )
    ax3.text(0.0, 0.5, eq_text, fontsize=16, va='center', ha='left', linespacing=2.2)


    plt.savefig(output_path, bbox_inches='tight', pad_inches=0.1)
    plt.close()



def compute_focus_values(heatmap):
    """Return raw FI values for the 4 quadrants."""
    h, w = heatmap.shape
    mid_h, mid_w = h // 2, w // 2
    
    fi_values = [
        np.sum(heatmap[:mid_h, :mid_w]),
        np.sum(heatmap[:mid_h, mid_w:]),
        np.sum(heatmap[mid_h:, :mid_w]),
        np.sum(heatmap[mid_h:, mid_w:])
    ]
    return fi_values

def calculate_score_from_fi(fi_values):
    target_act = fi_values[0] + fi_values[3]
    total_act = sum(fi_values)
    return target_act / total_act if total_act > 0 else 0.0




def main():
    parser = argparse.ArgumentParser(description="SHAM Focus Score Evaluation (BRISC2025)")
    parser.add_argument("--dataset_config", type=str, default="configs/datasets/brisc2025.yaml")
    parser.add_argument("--model_config", type=str, default="configs/model.yaml")
    parser.add_argument("--alpha", type=float, default=0.70)
    parser.add_argument("--num_mosaics", type=int, default=50)
    parser.add_argument("--num_samples", type=int, default=None,
                       help="Alias for --num_mosaics")
    parser.add_argument(
        "--eval_class",
        type=str,
        default="all",
        choices=["all", "glioma", "meningioma", "pituitary", "no_tumor"],
        help="Which target class to evaluate: 'all' or a specific class",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", type=str, default="results/brisc2025/focus_score")
    args = parser.parse_args()
    effective_num_mosaics = args.num_samples if args.num_samples is not None else args.num_mosaics
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    
    dataset_config = load_config(args.dataset_config)
    model_config = load_config(args.model_config)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[INFO] Using device: {device}")
    
    weights_path = model_config['weights']['brisc2025_best']
    model = load_model(
        model_name=model_config['model_name'],
        num_classes=dataset_config['num_classes'],
        weights_path=weights_path,
        device=str(device)
    )
    target_layer = get_target_layer(model, model_config['model_name'])
    
    image_dict, class_names = load_brisc_images(dataset_config)
    transform = get_default_transforms()
    
    # We need a background that matches the input size (224x224)
    print("\n[INFO] Initializing SHAP Explainer...")
    bg_paths = random.sample(image_dict[0] + image_dict[1] + image_dict[2] + image_dict[3], 8)
    bg_tensors = []
    for p in bg_paths:
        _, t = load_and_prepare_image(p, transform, device)
        bg_tensors.append(t)
    background_data = torch.cat(bg_tensors, dim=0)
    
    shap_explainer = create_sham_explainer(model, background_data, device)
    
    base_out = output_dir / "focus_score_avg"
    methods = ['gradcam', 'shap', 'sham']
    details = {m: [] for m in methods}
    
    print(f"\n[INFO] Generating {effective_num_mosaics} mosaics per class for evaluation...")
    
    tumor_indices = [0, 1, 2]
    no_tumor_idx = 3
    class_to_idx = {name: idx for idx, name in enumerate(class_names)}
    if args.eval_class == "all":
        all_target_indices = [0, 1, 2, 3]
    else:
        all_target_indices = [class_to_idx[args.eval_class]]
    
    print(f"[INFO] eval_class={args.eval_class}")
    for target_cls_idx in all_target_indices:
        target_cls_name = class_names[target_cls_idx]
        print(f"\n>>> Evaluating Target Class: {target_cls_name}")
        
        if target_cls_idx == no_tumor_idx:
            noise_candidates_indices = tumor_indices
        else:
            noise_candidates_indices = [no_tumor_idx]
            
        for m in methods:
            (base_out / f"{m}_{target_cls_name}").mkdir(parents=True, exist_ok=True)
            
        count = 0
        pbar = tqdm(total=effective_num_mosaics, desc=f"Processing {target_cls_name}")
        
        while count < effective_num_mosaics:
            if len(image_dict[target_cls_idx]) < 2: 
                print(f"[WARN] Not enough images for {target_cls_name}")
                break
            
            noise_cls_idx = random.choice(noise_candidates_indices)
            if len(image_dict[noise_cls_idx]) < 2: continue
            
            targets = random.sample(image_dict[target_cls_idx], 2)
            noises = random.sample(image_dict[noise_cls_idx], 2)
            noise_cls_name = class_names[noise_cls_idx]
            
            mosaic_paths = [targets[0], noises[0], noises[1], targets[1]]
            class_labels_layout = [target_cls_name, noise_cls_name, noise_cls_name, target_cls_name]
            
            mosaic_np, _ = create_mosaic(mosaic_paths, transform, device)
            mosaic_tensor = prepare_mosaic_tensor(mosaic_np, transform, device)
            
            with torch.no_grad():
                outputs = model(mosaic_tensor)
                probs = torch.softmax(outputs, dim=1)
                
            explain_class = target_cls_idx
            
            try:
                gc_hm, shap_hm = calculate_raw_heatmaps(
                    model, shap_explainer, mosaic_tensor, explain_class, target_layer, device
                )
                sham_hm = calculate_sham(gc_hm, shap_hm, alpha=args.alpha, gamma=0.9, denoise_threshold=0.1)
            except Exception as e:
                print(f"Error computing heatmaps: {e}")
                continue
            
            from src.core.sham import normalize_heatmap
            heatmaps = {
                'gradcam': normalize_heatmap(gc_hm),
                'shap': normalize_heatmap(shap_hm),
                'sham': sham_hm
            }
            
            for m in methods:
                hm = heatmaps[m]
                fi = compute_focus_values(hm)
                score = calculate_score_from_fi(fi)
                
                details[m].append({
                    'sample_idx': count + 1,
                    'target_class': target_cls_name,
                    'noise_class': noise_cls_name,
                    'focus_score': score
                })
                
                if count < 5:
                    viz_path = base_out / f"{m}_{target_cls_name}" / f"flow_{target_cls_name}_{count}.png"
                    visualize_focus_score_flow(
                        mosaic_np, hm, fi, score, class_labels_layout, viz_path, m.upper()
                    )
            
            count += 1
            pbar.update(1)
        pbar.close()
    
    summary_lines = []
    summary_lines.append("="*80)
    summary_lines.append(f"{'METHOD':<10} | {'CLASS':<15} | {'AVG FOCUS SCORE':<25}")
    summary_lines.append("-" * 80)
    
    for m in methods:
        data = details[m]
        if not data: continue
        
        df = pd.DataFrame(data)
        out_csv = base_out / f"focus_score_details_{m}.csv"
        df.to_csv(out_csv, index=False)
        
        grouped = df.groupby('target_class')['focus_score'].agg(['mean', 'std'])
        for cls_name, row in grouped.iterrows():
            summary_lines.append(f"{m.upper():<10} | {cls_name:<15} | {row['mean']:.4f} ± {row['std']:.4f}")
    
    summary_lines.append("="*80)
    summary_text = "\n".join(summary_lines)
    print("\n" + summary_text)
    
    with open(output_dir / "focus_score_final_summary.txt", "w") as f:
        f.write(summary_text)

if __name__ == "__main__":
    main()
