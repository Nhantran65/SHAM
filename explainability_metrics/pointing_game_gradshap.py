"""
Spatial Pointing Game (S-PT) Metric Implementation for Grad-SHAP
Based on XAI evaluation methodology for stroke CT classification

This script evaluates and compares Grad-SHAP, Grad-CAM, and SHAP
explanations using the Pointing Game metric.

1. Pointing Game (Hit Rate):
   Measures whether the pixel of maximum importance (the "point")
   in an explanation heatmap falls within (or intersects with a 
   tolerance radius of) the ground-truth segmentation mask.
   A higher score (Hit Rate) is better, indicating the explanation
   is correctly "pointing" at the region of interest.
"""

import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import argparse
import gc
import cv2  # Thêm thư viện OpenCV để tải mask

import torch
import torch.nn as nn
import timm
from torch.utils.data import DataLoader
import shap
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from data_loader import StrokeCTDataset


# ============================================================================
# HELPER FUNCTIONS - MODEL AND DATA LOADING (Giữ nguyên)
# ============================================================================

def load_model_and_data(args):
    """Load the model and create data loaders for training and testing."""
    device = torch.device('cuda:1' if torch.cuda.is_available() else 'cpu')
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
# HELPER FUNCTIONS FOR HEATMAP COMPUTATION (Giữ nguyên)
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
    
    # Use positive SHAP values only (clip negative to 0)
    shap_positive = np.maximum(shap_heatmap, 0)
    s_min = shap_positive.min()
    s_max = shap_positive.max()
    if s_max - s_min > 1e-6:
        s_norm = (shap_positive - s_min) / (s_max - s_min)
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
# (THÊM MỚI) CÁC HÀM HELPER CHO POINTING GAME
# ============================================================================

def load_ground_truth_mask(mask_path: str) -> np.ndarray:
    """Load ground truth mask from file and resize."""
    try:
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            print(f"  [WARNING] Failed to load mask (is path correct?): {mask_path}")
            return None
        
        if mask.shape != (224, 224):
            mask = cv2.resize(mask, (224, 224), interpolation=cv2.INTER_NEAREST)
        
        # Nhị phân hóa mask (đảm bảo nó là 0 hoặc 1)
        mask = (mask > 0).astype(np.uint8)
        return mask
    
    except Exception as e:
        print(f"  [WARNING] Error loading mask {mask_path}: {e}")
        return None

# ============================================================================
# (THAY THẾ) HÀM TÍNH TOÁN METRIC - POINTING GAME
# ============================================================================

def compute_pointing_game_hit_rate(heatmap: np.ndarray, gt_mask: np.ndarray, tolerance_radius: int = 7) -> int:
    """
    Tính toán chỉ số Pointing Game (Hit/Miss) cho một heatmap.

    Args:
        heatmap (np.ndarray): Bản đồ giải thích (2D).
        gt_mask (np.ndarray): Mặt nạ ground-truth nhị phân (2D).
        tolerance_radius (int): Bán kính dung sai (theo pixel).

    Returns:
        int: 1 nếu là "Hit" (Trúng), 0 nếu là "Miss" (Trượt).
    """
    try:
        # 1. Tìm tọa độ (y, x) của pixel có giá trị cao nhất
        max_coord = np.unravel_index(np.argmax(heatmap), heatmap.shape)
        max_y, max_x = max_coord
        
        # 2. Tạo một lưới tọa độ (coordinate grid)
        yy, xx = np.indices(heatmap.shape)
        
        # 3. Tính bình phương khoảng cách từ mọi pixel đến điểm cao nhất
        distance_sq = (yy - max_y)**2 + (xx - max_x)**2
        
        # 4. Tạo một mặt nạ (mask) hình tròn với bán kính dung sai
        radius_mask = distance_sq <= tolerance_radius**2
        
        # 5. Kiểm tra sự giao thoa (intersection)
        #    np.logical_and kiểm tra pixel nào vừa nằm trong vòng tròn VÀ vừa nằm trong mask ground-truth
        intersection = np.logical_and(radius_mask, gt_mask > 0)
        
        # 6. Nếu có bất kỳ pixel nào giao nhau, đó là một "Hit"
        if np.any(intersection):
            return 1  # Hit
        else:
            return 0  # Miss
            
    except Exception as e:
        print(f"  [WARNING] Pointing Game calculation failed: {e}")
        return 0 # Mặc định là Miss nếu có lỗi

# ============================================================================
# (CẬP NHẬT) CÁC HÀM TRỰC QUAN HÓA
# ============================================================================

def plot_all_metrics_summary(results_summary, output_path):
    """Tạo biểu đồ tóm tắt cho tất cả các chỉ số (Grad-CAM, SHAP, Grad-SHAP)."""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    methods = ['Grad-CAM', 'SHAP', 'Grad-SHAP']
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
    
    colors = ['#3498db', '#e74c3c', '#2ecc71'] # Xanh dương, Đỏ, Xanh lá
    bars = ax.bar(methods, values, yerr=errors, capsize=10,
                 color=colors, alpha=0.8, edgecolor='black', linewidth=2)
    
    # Thêm nhãn giá trị
    for bar, val in zip(bars, values):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
               f'{val:.3f}',
               ha='center', va='bottom', fontweight='bold', fontsize=11)
    
    ax.set_title('Pointing Game (S-PT) Hit Rate Summary (Higher is Better)', fontsize=14, fontweight='bold')
    ax.set_ylabel('Hit Rate (0.0 - 1.0)', fontsize=12, fontweight='bold')
    ax.set_ylim(-0.1, 1.1)
    ax.grid(axis='y', linestyle='--', alpha=0.4)
    ax.tick_params(labelsize=11)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    
    print(f"[INFO] Summary plot saved: {output_path}")


# ============================================================================
# (CẬP NHẬT) HÀM THỰC THI CHÍNH
# ============================================================================

def main():
    """
    Hàm thực thi chính để đánh giá XAI bằng chỉ số Spatial Pointing Game (S-PT).
    
    Hàm này:
    1. Tải mô hình đã huấn luyện và dữ liệu kiểm tra
    2. Khởi tạo SHAP explainer
    3. Lặp qua các ảnh STROKE (nhãn 1)
    4. Bỏ qua nếu ảnh bị dự đoán sai hoặc không có mask
    5. Tính toán heatmap cho Grad-CAM, SHAP, và Grad-SHAP
    6. Tính toán Pointing Game Hit/Miss cho cả ba
    7. Tạo thống kê tóm tắt và trực quan hóa
    """
    parser = argparse.ArgumentParser(
        description='Spatial Pointing Game (S-PT) Metric Evaluation for XAI',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument('--model_name', type=str, required=True, 
                       help='Model architecture name (e.g., swinv2_tiny_window8_256)')
    parser.add_argument('--weights_path', type=str, required=True, 
                       help='Path to trained model weights (.pth file)')
    parser.add_argument('--data_path', type=str, required=True, 
                       help='Path to processed_data directory (for SHAP background)')
    parser.add_argument('--test_data_path', type=str, required=True, 
                       help='Path to External_Test directory (phải chứa thư mục MASKS)')
    parser.add_argument('--num_images', type=int, default=70, 
                       help='Number of STROKE images to evaluate')
    parser.add_argument('--output_dir', type=str, default='./pointing_game_eval/',
                       help='Output directory for results and visualizations')
    parser.add_argument('--tolerance_radius', type=int, default=7,
                       help='Tolerance radius (in pixels) for Pointing Game')
    
    args = parser.parse_args()
    
    print(f"\n{'='*80}")
    print(f"XAI Spatial Pointing Game (S-PT) Metric Evaluation")
    print(f"{'='*80}\n")
    print(f"Model: {args.model_name}")
    print(f"Evaluating: Grad-CAM vs. SHAP vs. Grad-SHAP")
    print(f"Target Images: {args.num_images} correctly classified Stroke images")
    print(f"Tolerance Radius: {args.tolerance_radius} pixels")
    print(f"Output Directory: {args.output_dir}\n")
    
    output_path = Path(args.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Thư mục chứa mask
    test_mask_dir = Path(args.test_data_path) / 'MASKS'
    if not test_mask_dir.exists():
        print(f"[ERROR] MASKS directory not found at: {test_mask_dir}")
        print("Please ensure your ground-truth segmentation masks are in that folder.")
        return

    # ========================================================================
    # STEP 1: Tải mô hình và dữ liệu
    # ========================================================================
    print("\n[STEP 1] Loading model and data...")
    model, train_loader, test_loader, device, test_image_ids = load_model_and_data(args)
    
    # ========================================================================
    # STEP 2: Khởi tạo SHAP explainer
    # ========================================================================
    shap_explainer = initialize_shap_explainer(model, train_loader, device)
    
    # Lấy layer mục tiêu cho Grad-CAM
    target_layer = model.stages[-1].blocks[-1]
    
    # ========================================================================
    # STEP 3: Tính toán metrics cho mỗi ảnh kiểm tra
    # ========================================================================
    print(f"\n[STEP 3] Computing S-PT metric on Stroke images...")
    
    grad_cam_hits = []
    shap_hits = []
    grad_shap_hits = []
    
    processed_stroke_count = 0
    skipped_misclassified = 0
    skipped_no_mask = 0
    skipped_not_stroke = 0
    
    for batch_idx, (images, labels) in enumerate(test_loader):
        if processed_stroke_count >= args.num_images:
            break
        
        current_label = labels[0].item()
        image_id = test_image_ids[batch_idx]

        # CHỈ đánh giá ảnh Stroke (nhãn 1)
        if current_label == 0:
            skipped_not_stroke += 1
            continue
        
        images = images.to(device)
        
        # KIỂM TRA 1: Ảnh có bị dự đoán sai không? (Đã đồng bộ Stroke = 1+2)
        pred_class, probs = get_predicted_class(model, images, device)
        
        # Tính confidence và lớp mục tiêu
        if current_label in [1, 2]: # Nhãn thật là Stroke
            confidence = probs[1] + probs[2]
            stroke_class_idx = 1 if probs[1] > probs[2] else 2
            is_correct = confidence >= 0.6 # Ngưỡng tự tin 0.6
        else: # Nhãn thật là Normal
            confidence = probs[0]
            stroke_class_idx = 0
            is_correct = confidence >= 0.6

        if not is_correct:
            print(f"\n[SKIP] Image {image_id} - Low Confidence or Misclassified (Confidence: {confidence:.4f})")
            skipped_misclassified += 1
            continue
        
        # KIỂM TRA 2: Ảnh có mask ground-truth không? (Chỉ dành cho Stroke)
        if current_label in [1, 2]:
            mask_path = test_mask_dir / f"{image_id}.png"
            gt_mask = load_ground_truth_mask(str(mask_path))
            
            if gt_mask is None:
                print(f"\n[SKIP] Image {image_id} - No mask found at {mask_path}")
                skipped_no_mask += 1
                continue
        else:
            # Đối với Normal, Pointing Game không thực sự định nghĩa vùng trúng
            # Nhưng để đồng bộ, ta có thể bỏ qua hoặc xử lý riêng
            skipped_not_stroke += 1
            continue
            
        print(f"\n[{processed_stroke_count + 1}/{args.num_images}] Processing Stroke image (ID: {image_id})...")
        print(f"  True Label: {current_label}, Predicted: {stroke_class_idx}")
        
        try:
            # Tính toán 3 heatmaps
            print("  Calculating heatmaps (Grad-CAM, SHAP, Grad-SHAP)...")
            heatmap_gc = compute_gradcam_heatmap(model, images, stroke_class_idx, device, target_layer)
            heatmap_s = compute_shap_heatmap(shap_explainer, model, images, stroke_class_idx, device)
            heatmap_gs = compute_gradshap_heatmap(heatmap_gc, heatmap_s, alpha=0.5)

            # Tính toán Pointing Game cho cả 3
            print("  Computing Pointing Game metric...")
            hit_gc = compute_pointing_game_hit_rate(heatmap_gc, gt_mask, args.tolerance_radius)
            hit_s = compute_pointing_game_hit_rate(heatmap_s, gt_mask, args.tolerance_radius)
            hit_gs = compute_pointing_game_hit_rate(heatmap_gs, gt_mask, args.tolerance_radius)

            grad_cam_hits.append(hit_gc)
            shap_hits.append(hit_s)
            grad_shap_hits.append(hit_gs)
            
            print(f"  ✅ Grad-CAM: {'HIT' if hit_gc else 'MISS'}")
            print(f"  ✅ SHAP: {'HIT' if hit_s else 'MISS'}")
            print(f"  ✅ Grad-SHAP: {'HIT' if hit_gs else 'MISS'}")
            
            processed_stroke_count += 1
            gc.collect()
        
        except Exception as e:
            print(f"  ⚠️ Error processing image {image_id}: {e}")
            continue
    
    # ========================================================================
    # STEP 4: Tổng hợp kết quả và lưu
    # ========================================================================
    print(f"\n{'='*80}")
    print(f"Evaluation Complete - Aggregating Results")
    print(f"{'='*80}")
    print(f"[INFO] Processed {processed_stroke_count} correctly classified Stroke images")
    print(f"[INFO] Skipped: {skipped_not_stroke} (Not Stroke) | {skipped_misclassified} (Misclassified) | {skipped_no_mask} (No Mask)")
    print()
    
    if processed_stroke_count == 0:
        print("[ERROR] No images were processed. Check test data, labels, and mask paths.")
        return

    results_summary = {
        'gc_hit_rate_mean': np.mean(grad_cam_hits),
        'gc_hit_rate_std': np.std(grad_cam_hits),
        's_hit_rate_mean': np.mean(shap_hits),
        's_hit_rate_std': np.std(shap_hits),
        'gs_hit_rate_mean': np.mean(grad_shap_hits),
        'gs_hit_rate_std': np.std(grad_shap_hits),
    }
    
    # Tạo DataFrame
    df_results = pd.DataFrame({
        'Grad-CAM': {
            'mean_hit_rate': results_summary['gc_hit_rate_mean'],
            'std_hit_rate': results_summary['gc_hit_rate_std']
        },
        'SHAP': {
            'mean_hit_rate': results_summary['s_hit_rate_mean'],
            'std_hit_rate': results_summary['s_hit_rate_std']
        },
        'Grad-SHAP': {
            'mean_hit_rate': results_summary['gs_hit_rate_mean'],
            'std_hit_rate': results_summary['gs_hit_rate_std']
        }
    }).T
    
    # Lưu ra CSV
    csv_path = output_path / 'pointing_game_results.csv'
    df_results.to_csv(csv_path)
    print(f"[INFO] Results saved to: {csv_path}\n")
    print(df_results)
    print()
    
    # Lưu tóm tắt chi tiết
    summary_text = f"""
{'='*80}
XAI Spatial Pointing Game (S-PT) Evaluation Results
{'='*80}

Model: {args.model_name}
Number of Images Evaluated: {processed_stroke_count}
Tolerance Radius: {args.tolerance_radius} pixels

{'='*80}
POINTING GAME HIT RATE (Higher is Better)
{'='*80}
Metric Value: Mean ± Std. Dev.

- Grad-CAM:   {results_summary['gc_hit_rate_mean']:.4f} ± {results_summary['gc_hit_rate_std']:.4f}
- SHAP:       {results_summary['s_hit_rate_mean']:.4f} ± {results_summary['s_hit_rate_std']:.4f}
- Grad-SHAP:  {results_summary['gs_hit_rate_mean']:.4f} ± {results_summary['gs_hit_rate_std']:.4f}

Interpretation: Tỷ lệ phần trăm (%) mà điểm quan trọng nhất
(pixel có giá trị cao nhất) trong heatmap nằm trong hoặc
chạm vào (với bán kính dung sai) vùng đột quỵ thực tế.
{'='*80}
"""
    
    summary_file = output_path / 'evaluation_summary.txt'
    with open(summary_file, 'w') as f:
        f.write(summary_text)
    print(summary_text)
    print(f"[INFO] Summary saved to: {summary_file}")
    
    # ========================================================================
    # STEP 5: Tạo trực quan hóa
    # ========================================================================
    print("\n[STEP 5] Generating visualization...")
    
    # Biểu đồ tóm tắt cả 3 phương pháp
    plot_all_metrics_summary(results_summary, 
                            output_path / 'all_metrics_summary.png')
    
    print(f"\n{'='*80}")
    print(f"All outputs saved to: {args.output_dir}")
    print(f"{'='*80}\n")


if __name__ == '__main__':
    main()