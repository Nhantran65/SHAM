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
import sys

import torch
import torch.nn as nn
import timm
from torch.utils.data import DataLoader
import matplotlib.patches as patches

# Add project root to path
sys.path.append(str(Path(__file__).resolve().parent.parent.parent.parent.parent))

from src.core.data_loader import StrokeCTDataset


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
    test_root = Path(args.test_data_path)
    test_png_dir = test_root / 'PNG'
    if not test_png_dir.exists():
        test_png_dir = test_root / 'images'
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
    
    test_root = Path(test_data_path)
    test_png_dir = test_root / 'PNG'
    if not test_png_dir.exists():
        test_png_dir = test_root / 'images'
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

def compute_focus_score_full_mosaic_predict(mosaic_img, target_class, model, device, shap_explainer_448, target_layer, alpha=0.5):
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
            confidence = probs[0, 0].item()
        else: # Stroke
            # Lấy lớp cao nhất giữa Bleeding (1) và Ischemia (2)
            model_class = 1 if probs[0, 1] > probs[0, 2] else 2
            confidence = (probs[0, 1] + probs[0, 2]).item()
            
    # Trả về thêm confidence để main() có thể filter
    # 2. Grad-CAM
    cam = GradCAM(model=model, target_layers=[target_layer])
    with torch.enable_grad():
        gc_heatmap = cam(input_tensor=mosaic_tensor, targets=[ClassifierOutputTarget(model_class)])[0]
    del cam; torch.cuda.empty_cache(); gc.collect()
    
    # 3. SHAP
    with torch.enable_grad():
        input_for_shap = mosaic_tensor.clone().detach().requires_grad_(True)
        shap_values = shap_explainer_448.shap_values(input_for_shap, nsamples=20) 
        shap_for_class = shap_values[0, model_class, :, :, :]
        shap_heatmap = np.mean(shap_for_class, axis=2)
    del input_for_shap; torch.cuda.empty_cache(); gc.collect()

    # 4. Normalize, Blend & DENOISE (New Synchronization)
    gc_norm = (gc_heatmap - gc_heatmap.min()) / (gc_heatmap.max() - gc_heatmap.min() + 1e-8)
    shap_pos = np.maximum(shap_heatmap, 0)
    s_norm = (shap_pos - shap_pos.min()) / (shap_pos.max() - shap_pos.min() + 1e-8)
    grad_shap = (alpha * gc_norm + (1 - alpha) * s_norm) ** 0.9
    
    # Apply 10% Denoising
    threshold = 0.1 * grad_shap.max()
    grad_shap[grad_shap < threshold] = 0

    # 5. Calculate Values
    h, w = grad_shap.shape
    mid_h, mid_w = h // 2, w // 2
    
    fi_values = [
        np.sum(grad_shap[:mid_h, :mid_w]),  # TL
        np.sum(grad_shap[:mid_h, mid_w:]),  # TR
        np.sum(grad_shap[mid_h:, :mid_w]),  # BL
        np.sum(grad_shap[mid_h:, mid_w:])   # BR
    ]
    
    TP = fi_values[0] + fi_values[3]
    TN = fi_values[1] + fi_values[2]
    focus_score = TP / (TP + TN) if (TP + TN) > 0 else 0.0

    return focus_score, grad_shap, fi_values, confidence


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
    parser.add_argument("--output_dir", type=str, default="results/brain_stroke/focus_score")
    parser.add_argument("--alpha", type=float, default=0.5, help="Grad-SHAP blending weight")
    parser.add_argument("--seed", type=int, default=200, help="Random seed for sampling")
    parser.add_argument("--num_samples", type=int, default=10, help="Number of mosaics to sample per class")
    parser.add_argument("--num_images", type=int, default=None, help="Alias for --num_samples")
    parser.add_argument("--eval_label", type=str, default="all", choices=["all", "stroke", "normal"], help="Label to evaluate")
    parser.add_argument("--min_confidence", type=float, default=0.6, help="Min confidence to accept a mosaic")
    args = parser.parse_args()
    effective_num_samples = args.num_images if args.num_images is not None else args.num_samples

    output_path = Path(args.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    model, train_loader, test_loader, device, _, transform = load_model_and_data(args)
    shap_explainer_448 = initialize_shap_explainer_448(model, train_loader, device)
    image_dict = build_image_dict(args.test_data_path, model, device)

    target_layer = model.stages[-1].blocks[-1]
    rng = random.Random(args.seed)

    # Lọc class theo yêu cầu
    all_arrangements = [("Normal", 0), ("Stroke", 1)]
    if args.eval_label == "normal":
        arrangements = [("Normal", 0)]
    elif args.eval_label == "stroke":
        arrangements = [("Stroke", 1)]
    else:
        arrangements = all_arrangements

    results = {0: [], 1: []}
    detailed_data = [] # Lưu dữ liệu chi tiết cho CSV

    print(f"\n[INFO] Starting Focus Score Evaluation ({effective_num_samples} samples per class)...")
    print(f"[INFO] Dataset stats: Normal={len(image_dict[0])}, Stroke={len(image_dict[1])}")
    
    for label, target_class in arrangements:
        if len(image_dict[target_class]) < 2 or len(image_dict[1 - target_class]) < 2:
            print(f"[WARN] Not enough images for {label} mosaic. Skipping.")
            continue

        print(f"\n>>> Processing Class: {label}")
        
        processed_count = 0
        max_attempts = effective_num_samples * 5 # Tăng giới hạn thử để đảm bảo đủ mẫu
        attempts = 0

        while processed_count < effective_num_samples and attempts < max_attempts:
            attempts += 1
            # 1. Tạo dữ liệu Mosaic ngẫu nhiên
            mosaic_paths = sample_mosaic_paths(image_dict, target_class, rng)
            mosaic_img, _ = create_fixed_mosaic(mosaic_paths, transform, device)

            # 2. Tính toán Score & Heatmap
            focus_score, full_heatmap, fi_values, confidence = compute_focus_score_full_mosaic_predict(
                mosaic_img, target_class, model, device, shap_explainer_448, target_layer, alpha=args.alpha
            )

            # Kiểm tra confidence
            if confidence < args.min_confidence:
                # Nếu không đủ confidence, bỏ qua mẫu này và thử lại
                continue

            results[target_class].append(focus_score)
            
            # Lưu dữ liệu chi tiết (chỉ sample_idx và focus_score)
            detailed_data.append({
                'sample_idx': processed_count + 1,
                'focus_score': focus_score
            })

            # 3. Chỉ vẽ và lưu ảnh cho mẫu đầu tiên để minh họa
            if processed_count == 0:
                class_names_display = ["Normal", "Stroke"] 
                pos_name = class_names_display[target_class]
                neg_name = class_names_display[1 - target_class]
                current_labels = [pos_name, neg_name, neg_name, pos_name]

                viz_filename = f"focus_score_flow_{label.lower()}_alpha{args.alpha}.png"
                viz_path = output_path / viz_filename
                
                visualize_focus_score_flow(
                    mosaic_img, full_heatmap, fi_values, focus_score, 
                    current_labels, viz_path
                )
                print(f"  [Sample 1] Visualization saved to: {viz_path}")

            processed_count += 1
            print(f"  Progress: {processed_count}/{effective_num_samples} (Confidence: {confidence:.4f})", end="\r")
        
        if processed_count < effective_num_samples:
            print(f"\n  [WARN] Could only find {processed_count} high-confidence mosaics after {attempts} attempts.")
        print() # New line after finishing samples for a class

    # --- LƯU VÀ IN KẾT QUẢ ---
    # 1. Xuất CSV chi tiết
    if detailed_data:
        df_detailed = pd.DataFrame(detailed_data)
        csv_path = output_path / f"focus_score_details_alpha{args.alpha}.csv"
        df_detailed.to_csv(csv_path, index=False)
        print(f"\n[INFO] Detailed results saved to: {csv_path}")

    # 2. Tính toán summary
    summary_lines = []
    summary_lines.append("="*50)
    summary_lines.append(f"{'CLASS':<15} | {'AVG FOCUS SCORE (alpha=' + str(args.alpha) + ')':<25}")
    summary_lines.append("-" * 50)
    
    for label, target_class in arrangements:
        scores = results[target_class]
        if scores:
            avg = np.mean(scores)
            std = np.std(scores)
            summary_lines.append(f"{label:<15} | {avg:.4f} ± {std:.4f}")
    summary_lines.append("="*50)

    summary_text = "\n".join(summary_lines)
    print("\n" + summary_text)

    # 3. Xuất file Summary TXT
    summary_path = output_path / f"focus_score_summary_alpha{args.alpha}.txt"
    with open(summary_path, "w") as f:
        f.write(summary_text)
        f.write(f"\nTotal Samples: {len(detailed_data)}")
        f.write(f"\nAlpha: {args.alpha}")
        f.write(f"\nMin Confidence: {args.min_confidence}")
    
    print(f"[INFO] Summary saved to: {summary_path}")
    print("\nAll Done.")

if __name__ == "__main__":
    main()