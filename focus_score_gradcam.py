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
import argparse

import torch
import torch.nn as nn
import timm
from torch.utils.data import DataLoader
import matplotlib.patches as patches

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


def load_and_prepare_image(image_path: str, transform, device: torch.device):
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Unable to read image: {image_path}")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, (224, 224))
    tensor = transform(Image.fromarray(image)).unsqueeze(0).to(device)
    return image, tensor

def create_fixed_mosaic(image_paths, transform, device):
    tensors = []
    tiles = []
    for path in image_paths:
        tile, tensor = load_and_prepare_image(path, transform, device)
        tiles.append(tile)
        tensors.append(tensor)
    top = np.concatenate((tiles[0], tiles[1]), axis=1)
    bottom = np.concatenate((tiles[2], tiles[3]), axis=1)
    mosaic = np.concatenate((top, bottom), axis=0)
    return mosaic, tensors

def sample_mosaic_paths(image_dict, target_class, rng):
    positive = rng.sample(image_dict[target_class], 2)
    negative = rng.sample(image_dict[1 - target_class], 2)
    # Order: [TL (Pos), TR (Neg), BL (Neg), BR (Pos)]
    return [positive[0], negative[0], negative[1], positive[1]]

def initialize_shap_explainer_448(model, train_loader, device):
    print("[INFO] Creating 448x448 background data for SHAP...")
    background_batches = []
    for images, _ in train_loader:
        if len(images) >= 8:
            bg_imgs = images[:8].to(device)
            for i in range(0, 8, 4):
                top = torch.cat((bg_imgs[i], bg_imgs[i+1]), dim=2)
                bottom = torch.cat((bg_imgs[i+2], bg_imgs[i+3]), dim=2)
                mosaic = torch.cat((top, bottom), dim=1)
                background_batches.append(mosaic.unsqueeze(0))
            break
    background_data_448 = torch.cat(background_batches, dim=0)
    import shap
    return shap.GradientExplainer(model, background_data_448)

def compute_mosaic_focus_score(mosaic_img, target_class, model, device, shap_explainer_448, target_layer, method='gradshap', alpha=0.5):
    """
    Calculate Focus Score for a mosaic image using either 'gradcam' or 'gradshap'.
    method: 'gradcam' or 'gradshap'
    """
    import torchvision.transforms as transforms
    import gc
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
    
    transform_norm = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    mosaic_tensor = transform_norm(Image.fromarray(mosaic_img)).unsqueeze(0).to(device)
    
    # 1. Predict & Synchronized Confidence
    model.eval()
    with torch.no_grad():
        output = model(mosaic_tensor)
        probs = torch.softmax(output, dim=1)
        
        # Đồng bộ logic chọn lớp mục tiêu cho Mosaic
        if target_class == 0: # Normal
            model_class = 0
            confidence = probs[0, 0]
        else: # Stroke
            # Lấy lớp cao nhất giữa Bleeding (1) và Ischemia (2)
            model_class = 1 if probs[0, 1] > probs[0, 2] else 2
            confidence = probs[0, 1] + probs[0, 2]
            
    # Lọc độ tự tin (Ngưỡng 0.6)
    if confidence < 0.6:
        print(f"  [WARN] Mosaic confidence too low ({confidence:.4f}). Heatmap may be unreliable.")

    # 2. Generate Heatmap based on selected method
    if method.lower() == 'gradcam':
        # Grad-CAM only
        cam = GradCAM(model=model, target_layers=[target_layer])
        with torch.enable_grad():
            gc_heatmap = cam(input_tensor=mosaic_tensor, targets=[ClassifierOutputTarget(model_class)])[0]
        del cam; torch.cuda.empty_cache(); gc.collect()
        
        # Normalize
        heatmap = (gc_heatmap - gc_heatmap.min()) / (gc_heatmap.max() - gc_heatmap.min() + 1e-8)
        
    elif method.lower() == 'gradshap':
        # Grad-CAM + SHAP blending
        # Grad-CAM component
        cam = GradCAM(model=model, target_layers=[target_layer])
        with torch.enable_grad():
            gc_heatmap = cam(input_tensor=mosaic_tensor, targets=[ClassifierOutputTarget(model_class)])[0]
        del cam; torch.cuda.empty_cache(); gc.collect()
        
        # SHAP component
        with torch.enable_grad():
            input_for_shap = mosaic_tensor.clone().detach().requires_grad_(True)
            shap_values = shap_explainer_448.shap_values(input_for_shap, nsamples=20) 
            shap_for_class = shap_values[0, model_class, :, :, :]
            shap_heatmap = np.mean(shap_for_class, axis=2)
        del input_for_shap; torch.cuda.empty_cache(); gc.collect()

        gc_norm = (gc_heatmap - gc_heatmap.min()) / (gc_heatmap.max() - gc_heatmap.min() + 1e-8)
        shap_pos = np.maximum(shap_heatmap, 0)
        s_norm = (shap_pos - shap_pos.min()) / (shap_pos.max() - shap_pos.min() + 1e-8)
        # heatmap = (alpha * gc_norm + (1 - alpha) * s_norm) ** 0.9
        heatmap = alpha * gc_norm + (1 - alpha) * s_norm
    else:
        raise ValueError(f"Invalid method: {method}. Choose 'gradcam' or 'gradshap'.")

    # 3. Apply 10% Denoising
    threshold = 0.1 * heatmap.max()
    heatmap[heatmap < threshold] = 0

    # 4. Calculate Focus Score
    h, w = heatmap.shape
    mid_h, mid_w = h // 2, w // 2
    
    fi_values = [
        np.sum(heatmap[:mid_h, :mid_w]),  # TL
        np.sum(heatmap[:mid_h, mid_w:]),  # TR
        np.sum(heatmap[mid_h:, :mid_w]),  # BL
        np.sum(heatmap[mid_h:, mid_w:])   # BR
    ]
    
    TP = fi_values[0] + fi_values[3]
    TN = fi_values[1] + fi_values[2]
    focus_score = TP / (TP + TN) if (TP + TN) > 0 else 0.0

    return focus_score, heatmap, fi_values


# --- HÀM VẼ VISUALIZATION MỚI (Flow Diagram) ---
def visualize_focus_score_flow(mosaic_img, full_heatmap, fi_values, focus_score, class_labels_layout, output_path):
    """
    Vẽ sơ đồ luồng giống ảnh mẫu: Mosaic -> Heatmap -> Equation.
    class_labels_layout: List 4 tên class tương ứng [TL, TR, BL, BR]
    """
    # Tạo figure rộng để chứa 3 thành phần ngang
    fig = plt.figure(figsize=(18, 5), dpi=300)
    # Grid 5 cột: [Image, Arrow1, Heatmap, Arrow2, Equation]
    gs = fig.add_gridspec(1, 5, width_ratios=[1, 0.15, 1, 0.15, 1.4], wspace=0.05)
    
    # 1. INPUT MOSAIC
    ax1 = fig.add_subplot(gs[0])
    ax1.imshow(mosaic_img)
    ax1.axis('off')
    
    # Thêm nhãn class text bên ngoài ảnh (như mẫu 'cervix_pab', 'cervix_mep'...)
    # Tọa độ: x=0 (trái), x=224 (giữa), y=0 (trên), y=224 (giữa), y=448 (dưới)
    # Labels trên đầu (Top Left, Top Right)
    ax1.text(0, -10, class_labels_layout[0], fontsize=13, ha='left', va='bottom', color='#333333')
    ax1.text(224, -10, class_labels_layout[1], fontsize=13, ha='left', va='bottom', color='#333333')
    # Labels dưới đáy (Bot Left, Bot Right)
    ax1.text(0, 458, class_labels_layout[2], fontsize=13, ha='left', va='top', color='#333333')
    ax1.text(224, 458, class_labels_layout[3], fontsize=13, ha='left', va='top', color='#333333')

    # 2. ARROW 1
    ax_arr1 = fig.add_subplot(gs[1])
    ax_arr1.axis('off')
    # Vẽ mũi tên block rỗng
    arrow1 = patches.FancyArrowPatch((0.1, 0.5), (0.9, 0.5), transform=ax_arr1.transAxes,
                                     arrowstyle='simple,head_length=0.7,head_width=0.8,tail_width=0.3',
                                     facecolor='white', edgecolor='#2F4F4F', linewidth=1.5, mutation_scale=40)
    ax_arr1.add_patch(arrow1)

    # 3. HEATMAP & FI VALUES
    ax2 = fig.add_subplot(gs[2])
    ax2.imshow(full_heatmap, cmap='viridis') # 'viridis' giống ảnh mẫu
    ax2.axis('off')
    
    # Hiển thị giá trị FI (Focus Importance) bên ngoài heatmap như ảnh mẫu
    # FI TL & TR (Trên đầu)
    ax2.text(0, -10, f"{fi_values[0]:.2f}", fontsize=13, ha='left', va='bottom', color='black')
    ax2.text(224, -10, f"{fi_values[1]:.2f}", fontsize=13, ha='left', va='bottom', color='black')
    # FI BL & BR (Dưới đáy)
    ax2.text(0, 458, f"{fi_values[2]:.2f}", fontsize=13, ha='left', va='top', color='black')
    ax2.text(224, 458, f"{fi_values[3]:.2f}", fontsize=13, ha='left', va='top', color='black')

    # 4. ARROW 2
    ax_arr2 = fig.add_subplot(gs[3])
    ax_arr2.axis('off')
    arrow2 = patches.FancyArrowPatch((0.1, 0.5), (0.9, 0.5), transform=ax_arr2.transAxes,
                                     arrowstyle='simple,head_length=0.7,head_width=0.8,tail_width=0.3',
                                     facecolor='white', edgecolor='#2F4F4F', linewidth=1.5, mutation_scale=40)
    ax_arr2.add_patch(arrow2)

    # 5. EQUATION
    ax3 = fig.add_subplot(gs[4])
    ax3.axis('off')
    
    # Tính toán cho công thức
    pos_sum = fi_values[0] + fi_values[3]
    neg_sum = fi_values[1] + fi_values[2]
    total_val = pos_sum + neg_sum
    
    # Format text kiểu Latex
    # \mathsf để tạo font sans-serif gọn gàng
    eq_text = (
        r"$\mathsf{Focus\ score}$" + "\n\n"
        r"$= \frac{" + f"{fi_values[0]:.2f} + {fi_values[3]:.2f}" + r"}{" + 
        f"{fi_values[0]:.2f} + {fi_values[1]:.2f} + {fi_values[2]:.2f} + {fi_values[3]:.2f}" + r"}$" + "\n\n"
        r"$= \mathbf{" + f"{focus_score:.3f}" + r"}$"
    )
    
    # Căn chỉnh text nằm giữa theo chiều dọc
    ax3.text(0.0, 0.5, eq_text, fontsize=16, va='center', ha='left', linespacing=2.2)

    plt.tight_layout()
    plt.savefig(output_path, bbox_inches='tight', pad_inches=0.1)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Fixed Grad-SHAP focus score mosaics")
    parser.add_argument("--model_name", type=str, required=True, help="Model architecture")
    parser.add_argument("--weights_path", type=str, required=True, help="Path to weights")
    parser.add_argument("--data_path", type=str, required=True, help="Processed data dir")
    parser.add_argument("--test_data_path", type=str, required=True, help="External test dir")
    parser.add_argument("--output_dir", type=str, default="./viz_results")
    parser.add_argument("--alpha", type=float, default=0.5, help="Grad-SHAP blending weight")
    parser.add_argument("--seed", type=int, default=200, help="Random seed for sampling")
    args = parser.parse_args()

    output_path = Path(args.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    model, train_loader, test_loader, device, _, transform = load_model_and_data(args)
    shap_explainer_448 = initialize_shap_explainer_448(model, train_loader, device)
    image_dict = build_image_dict(args.test_data_path, model, device)

    target_layer = model.stages[-1].blocks[-1]
    rng = random.Random(args.seed)

    # Chạy visualize cho từng class đại diện (Normal vs Stroke)
    arrangements = [("Normal", 0), ("Stroke", 1)]

    print("\nGenerating visualization flow...\n")
    for label, target_class in arrangements:
        if len(image_dict[target_class]) < 2 or len(image_dict[1 - target_class]) < 2:
            print(f"[WARN] Not enough images for {label} mosaic. Skipping.")
            continue

        # 1. Tạo dữ liệu Mosaic
        mosaic_paths = sample_mosaic_paths(image_dict, target_class, rng)
        mosaic_img, _ = create_fixed_mosaic(mosaic_paths, transform, device)

        # 2. Tính toán Score & Heatmap theo từng method
        for method in ["gradshap", "gradcam"]:
            fs, heatmap, fi = compute_mosaic_focus_score(
                mosaic_img, target_class, model, device, shap_explainer_448, target_layer, 
                method=method, alpha=args.alpha
            )

            # 3. Chuẩn bị Label Text
            class_names_display = ["Normal", "Stroke"] 
            pos_name = class_names_display[target_class]
            neg_name = class_names_display[1 - target_class]
            current_labels = [pos_name, neg_name, neg_name, pos_name]

            # 4. Vẽ và lưu ảnh
            viz_filename = f"focus_score_flow_{label.lower()}_{method}.png"
            viz_path = output_path / viz_filename
            
            visualize_focus_score_flow(
                mosaic_img, heatmap, fi, fs, 
                current_labels, viz_path
            )

            print(f"[DONE] Saved visualization for {label} ({method}) -> {viz_path}")
            print(f"       {method.upper()} Focus Score: {fs:.4f}")

    print("\nAll Done.")

if __name__ == "__main__":
    main()