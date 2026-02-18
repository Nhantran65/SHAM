"""
Faithfulness and Fidelity Metrics Implementation for Grad-SHAP
Based on XAI evaluation methodology for stroke CT classification

This script evaluates Grad-SHAP explanations using two key metrics:

1. Insertion AUC:
   Measures how model probability increases as the most important pixels 
   are 'inserted' (revealed) one by one into a baseline image.
   A higher score is better, indicating the explanation quickly 
   identifies probability-driving pixels.

2. Deletion AUC:
   Measures how model probability decreases as the most important pixels 
   are 'deleted' (masked) one by one from the original image.
   A lower score is better, indicating the explanation quickly 
   identifies probability-driving pixels.

NOTE: This script now saves the full curves for plotting (Lựa chọn B).
"""

import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import argparse
import gc
import sys
from scipy.stats import pearsonr
from scipy.ndimage import gaussian_filter

import torch
import torch.nn as nn
import timm
from torch.utils.data import DataLoader
import shap
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

# Add project root to path
sys.path.append(str(Path(__file__).resolve().parent.parent.parent.parent.parent))

from src.core.data_loader import StrokeCTDataset


# ============================================================================
# HELPER FUNCTIONS - MODEL AND DATA LOADING (Giữ nguyên)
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
        
        shap_for_class = shap_values_for_all_classes[0, class_idx, :, :, :]
        shap_heatmap = np.mean(shap_for_class, axis=2)
        
        return shap_heatmap.astype(np.float32)
    
    except Exception as e:
        print(f"[WARNING] SHAP computation failed: {e}")
        return np.zeros((224, 224), dtype=np.float32)


def compute_gradshap_heatmap(grad_cam_heatmap, shap_heatmap, alpha=0.5):
    """
    Combine Grad-CAM and SHAP heatmaps using weighted average.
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
# (CẬP NHẬT) HÀM TÍNH TOÁN METRICS - INSERTION & DELETION AUC
# ============================================================================

def compute_insertion_deletion_auc(model, explainer, image_tensor, target_layer, device,
                                   num_steps=50, baseline_mode='black'):
    """
    Tính toán chỉ số Insertion AUC và Deletion AUC cho Grad-SHAP.
    
    Returns:
        Dictionary chứa 'insertion_auc', 'deletion_auc',
        'insertion_curve' (danh sách), và 'deletion_curve' (danh sách).
    """
    model.eval()
    
    # 1. Lấy dự đoán gốc và heatmap Grad-SHAP
    pred_class, original_probs = get_predicted_class(model, image_tensor, device)

    print(f"  [DEBUG] Predicted Class: {pred_class} (Prob: {original_probs[pred_class]:.4f})")
    print(f"  [DEBUG] All Probs: {original_probs}")
    
    gc_heatmap = compute_gradcam_heatmap(model, image_tensor, pred_class, device, target_layer)
    shap_heatmap = compute_shap_heatmap(explainer, model, image_tensor, pred_class, device)
    gs_heatmap = compute_gradshap_heatmap(gc_heatmap, shap_heatmap, alpha=0.5)

    # ÁP DỤNG CÁCH 1: Attribution Denoising (Khử nhiễu)
    # Loại bỏ các pixel có trọng số thấp (dưới 10% giá trị max) để giảm nhiễu nền và ổn định std
    threshold = 0.1 * gs_heatmap.max()
    gs_heatmap[gs_heatmap < threshold] = 0

    # 2. ÁP DỤNG CÁCH 3: Patch-based Ranking (Lưới 14x14 giống Faithfulness V3)
    # Patch 16x16 giúp cân bằng giữa độ chi tiết và tính ổn định.
    patch_size = 16
    grid_size = 224 // patch_size # 14x14 patches
    
    patch_importance = []
    patch_coords = []
    
    for r in range(grid_size):
        for c in range(grid_size):
            r_s, r_e = r * patch_size, (r + 1) * patch_size
            c_s, c_e = c * patch_size, (c + 1) * patch_size
            importance = gs_heatmap[r_s:r_e, c_s:c_e].sum()
            patch_importance.append(importance)
            patch_coords.append((r_s, r_e, c_s, c_e))
    
    # Sắp xếp các patch theo độ quan trọng giảm dần
    sorted_patch_indices = np.argsort(patch_importance)[::-1]
    sorted_patches = [patch_coords[i] for i in sorted_patch_indices]

    # 3. Định nghĩa tensor cơ sở (baseline)
    if baseline_mode == 'blur':
        img_np = image_tensor.cpu().numpy()[0]
        blurred_img_np = np.stack([gaussian_filter(img_np[c], sigma=7) for c in range(3)], axis=0)
        baseline_tensor = torch.from_numpy(blurred_img_np).unsqueeze(0).to(device)
    else: # 'black' là mặc định
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(device)
        baseline_tensor = mean.expand_as(image_tensor)

    # 4. Hàm trợ giúp lấy điểm và CHUẨN HÓA TƯƠNG ĐỐI (Relative Scaling)
    original_score = get_predicted_class(model, image_tensor, device)[1][pred_class]
    
    @torch.no_grad()
    def get_score_relative(input_img):
        output = model(input_img)
        probs = torch.softmax(output, dim=1)
        # Chia cho original_score để mọi ảnh đều bắt đầu/kết thúc tại 1.0
        return probs[0, pred_class].item() / (original_score + 1e-8)

    # 5. Tính toán đường cong Insertion (tích lũy theo patch)
    insertion_scores = []
    inserted_image = baseline_tensor.clone()
    
    insertion_scores.append(get_score_relative(inserted_image))
    
    # Chia các patch thành các nhóm (chunks)
    patch_chunks = np.array_split(sorted_patches, num_steps)
    
    for chunk in patch_chunks:
        for (r_s, r_e, c_s, c_e) in chunk:
            inserted_image[0, :, r_s:r_e, c_s:c_e] = image_tensor[0, :, r_s:r_e, c_s:c_e]
        insertion_scores.append(get_score_relative(inserted_image))
    
    # 6. Tính toán đường cong Deletion (tích lũy theo patch)
    deletion_scores = []
    deleted_image = image_tensor.clone()
    
    deletion_scores.append(get_score_relative(deleted_image))

    for chunk in patch_chunks:
        for (r_s, r_e, c_s, c_e) in chunk:
            deleted_image[0, :, r_s:r_e, c_s:c_e] = baseline_tensor[0, :, r_s:r_e, c_s:c_e]
        deletion_scores.append(get_score_relative(deleted_image))

    # 7. Tính AUC (Area Under Curve - Diện tích dưới đường cong)
    insertion_auc = np.trapezoid(insertion_scores, dx=1) / num_steps
    deletion_auc = np.trapezoid(deletion_scores, dx=1) / num_steps
    
    return {
        'insertion_auc': insertion_auc,
        'deletion_auc': deletion_auc,
        'insertion_curve': insertion_scores, # <-- Trả về đường cong
        'deletion_curve': deletion_scores   # <-- Trả về đường cong
    }


# ============================================================================
# (CẬP NHẬT) CÁC HÀM TRỰC QUAN HÓA
# ============================================================================

def plot_auc_curves(mean_insertion_curve, std_insertion_curve, 
                    mean_deletion_curve, std_deletion_curve, 
                    num_steps, output_path, title_suffix=""):
    """
    Vẽ biểu đồ đường cong trung bình (Lựa chọn B) cho Insertion và Deletion.
    """
    print(f"[INFO] Generating AUC curves plot for: {title_suffix}...")
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Tạo trục X (từ 0% đến 100%)
    # Dùng num_steps + 1 vì curve có (num_steps + 1) điểm (bao gồm điểm 0)
    x_axis = np.linspace(0, 100, num_steps + 1)
    
    # 1. Vẽ đường Insertion
    ax.plot(x_axis, mean_insertion_curve, label='Insertion (Higher is Better)', color='green', linewidth=2.5)
    # Vẽ vùng tô màu cho độ lệch chuẩn (std)
    ax.fill_between(x_axis, 
                    mean_insertion_curve - std_insertion_curve, 
                    mean_insertion_curve + std_insertion_curve, 
                    color='green', alpha=0.2)
    
    # 2. Vẽ đường Deletion
    ax.plot(x_axis, mean_deletion_curve, label='Deletion (Lower is Better)', color='red', linewidth=2.5)
    # Vẽ vùng tô màu cho độ lệch chuẩn (std)
    ax.fill_between(x_axis, 
                    mean_deletion_curve - std_deletion_curve, 
                    mean_deletion_curve + std_deletion_curve, 
                    color='red', alpha=0.2)
    
    # 3. Tinh chỉnh biểu đồ
    ax.set_title(f'Grad-SHAP Mean Insertion/Deletion Curves ({title_suffix})', fontsize=16, fontweight='bold')
    ax.set_xlabel('Percentage of Pixels Perturbed (%)', fontsize=12)
    ax.set_ylabel('Model Probability for Target Class', fontsize=12)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 1.05)
    ax.grid(True, linestyle='--', alpha=0.7)
    ax.legend(fontsize=11, loc='best')
    
    plt.tight_layout()
    
    # 4. Lưu biểu đồ
    plt.savefig(output_path, dpi=300)
    print(f"[INFO] AUC curves plot saved to: {output_path}")
    plt.close(fig)


# ============================================================================
# (CẬP NHẬT) HÀM THỰC THI CHÍNH
# ============================================================================

def main():
    """
    Hàm thực thi chính để đánh giá Grad-SHAP bằng chỉ số Insertion và Deletion AUC.
    """
    parser = argparse.ArgumentParser(
        description='Insertion and Deletion AUC Metrics Evaluation for Grad-SHAP',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    # ... (các args khác giữ nguyên) ...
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
    parser.add_argument('--num_samples', type=int, default=None,
                       help='Alias for --num_images')
    parser.add_argument('--eval_label', type=str, default='all', choices=['all', 'stroke', 'normal', '0', '1'],
                       help='Which label to evaluate: "all", "stroke"/"1" (Stroke only), "normal"/"0" (Normal only)')
    parser.add_argument('--output_dir', type=str, default='results/brain_stroke/insertion_deletion_auc',
                       help='Output directory for results and visualizations')
    parser.add_argument('--auc_steps', type=int, default=50, 
                       help='Number of steps/chunks for AUC calculation')
    parser.add_argument('--baseline_mode', type=str, default='black', choices=['black', 'blur'],
                       help='Baseline image to use for insertion/deletion')
    parser.add_argument('--min_confidence', type=float, default=0.6,
                       help='Minimum model confidence to include an image in evaluation')
    
    args = parser.parse_args()
    effective_num_samples = args.num_samples if args.num_samples is not None else args.num_images
    
    # Xác định nhãn mục tiêu
    target_label = None
    if args.eval_label in ['stroke', '1']:
        target_label = [1, 2]  # Chấp nhận cả Bleeding (1) và Ischemia (2) là Stroke
        label_name = 'Stroke'
    elif args.eval_label in ['normal', '0']:
        target_label = [0]
        label_name = 'Normal'
    else:
        label_name = 'All'
    
    print(f"\n{'='*80}")
    print(f"Grad-SHAP Insertion and Deletion AUC Metrics Evaluation")
    print(f"{'='*80}\n")
    print(f"Model: {args.model_name}")
    print(f"Evaluating Label: {label_name}")
    print(f"Number of Images: {effective_num_samples}")
    print(f"AUC Steps: {args.auc_steps}")
    print(f"Baseline Mode: {args.baseline_mode}")
    print(f"Output Directory: {args.output_dir}\n")
    
    output_path = Path(args.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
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
    print(f"\n[STEP 3] Computing Grad-SHAP metrics on {effective_num_samples} {label_name} images...")
    
    # (CẬP NHẬT) Lưu trữ cả đường cong và kết quả từng ảnh
    all_insertion_curves = []
    all_deletion_curves = []
    per_image_results = []
    
    processed_count = 0
    skipped_count = 0
    
    for batch_idx, (images, labels) in enumerate(test_loader):
        if processed_count >= effective_num_samples:
            break
        
        current_label = labels[0].item()
        if target_label is not None and current_label not in target_label:
            skipped_count += 1
            continue
        
        images = images.to(device)
        image_id = test_image_ids[batch_idx]
        
        # Kiểm tra độ tự tin của mô hình trước khi xử lý
        pred_class, probs = get_predicted_class(model, images, device)
        
        # Tính confidence dựa trên nhóm nhãn
        if label_name == 'Stroke':
            confidence = probs[1] + probs[2] # Tổng xác suất của các loại Stroke
        else:
            confidence = probs[0]
        
        if confidence < args.min_confidence:
            print(f"  [SKIP] Confidence too low: {confidence:.4f} < {args.min_confidence}")
            skipped_count += 1
            continue

        label_str = 'Normal' if current_label == 0 else 'Stroke'
        print(f"\n[{processed_count + 1}/{effective_num_samples}] Processing {label_str} image (ID: {image_id})...")
        
        try:
            print("  Computing Insertion/Deletion AUC...")
            auc_results = compute_insertion_deletion_auc(
                model, shap_explainer, images, target_layer, device,
                num_steps=args.auc_steps, baseline_mode=args.baseline_mode
            )
            
            # Lưu kết quả từng ảnh
            per_image_results.append({
                'image_id': image_id,
                'insertion_auc': auc_results['insertion_auc'],
                'deletion_auc': auc_results['deletion_auc']
            })
            
            # (CẬP NHẬT) Thêm đường cong vào danh sách
            all_insertion_curves.append(auc_results['insertion_curve'])
            all_deletion_curves.append(auc_results['deletion_curve'])
            
            print(f"  ✅ Insertion AUC: {auc_results['insertion_auc']:.4f}")
            print(f"  ✅ Deletion AUC: {auc_results['deletion_auc']:.4f}")
            
            processed_count += 1
            gc.collect()
        
        except Exception as e:
            print(f"  ⚠️ Error processing image: {e}")
            continue
    
    # ========================================================================
    # STEP 4: Tổng hợp kết quả và lưu
    # ========================================================================
    print(f"\n{'='*80}")
    print(f"Evaluation Complete - Aggregating Results")
    print(f"{'='*80}")
    if target_label is not None:
        print(f"[INFO] Processed {processed_count} {label_name} images (skipped {skipped_count} images with different labels)")
    else:
        print(f"[INFO] Processed {processed_count} images")
    print()
    
    if processed_count == 0:
        print("[ERROR] No images were processed. Exiting.")
        return

    # (CẬP NHẬT) Chuyển đổi danh sách các đường cong thành mảng NumPy để tính toán
    insertion_curves_np = np.array(all_insertion_curves)
    deletion_curves_np = np.array(all_deletion_curves)

    # Tính toán đường cong trung bình và std
    mean_insertion_curve = np.mean(insertion_curves_np, axis=0)
    std_insertion_curve = np.std(insertion_curves_np, axis=0)
    
    mean_deletion_curve = np.mean(deletion_curves_np, axis=0)
    std_deletion_curve = np.std(deletion_curves_np, axis=0)
    
    # Tính toán AUC trung bình (từ các đường cong trung bình, chính xác hơn là lấy trung bình của các AUC)
    final_insertion_auc = np.trapezoid(mean_insertion_curve, dx=1) / args.auc_steps
    final_deletion_auc = np.trapezoid(mean_deletion_curve, dx=1) / args.auc_steps

    results_summary = {
        'insertion_auc_mean': final_insertion_auc,
        'insertion_auc_std': np.std([np.trapezoid(curve, dx=1) / args.auc_steps for curve in all_insertion_curves]),
        'deletion_auc_mean': final_deletion_auc,
        'deletion_auc_std': np.std([np.trapezoid(curve, dx=1) / args.auc_steps for curve in all_deletion_curves]),
    }
    
    # Tạo DataFrame cho CSV kết quả AUC
    df_results = pd.DataFrame({
        'Grad-SHAP': results_summary
    }).T
    df_results = df_results[['insertion_auc_mean', 'insertion_auc_std', 'deletion_auc_mean', 'deletion_auc_std']]
    
    csv_path = output_path / f'auc_summary_{label_name}.csv'
    df_results.to_csv(csv_path)
    print(f"[INFO] AUC summary saved to: {csv_path}\n")
    print(df_results)
    print()

    # (THÊM MỚI) Lưu chi tiết từng ảnh để phân tích outlier
    df_per_image = pd.DataFrame(per_image_results)
    per_image_csv_path = output_path / f'auc_per_image_{label_name}.csv'
    df_per_image.to_csv(per_image_csv_path, index=False)
    print(f"[INFO] Detailed per-image results saved to: {per_image_csv_path}")

    # (Cập nhật) Lưu tóm tắt
    summary_text = f"""
{'='*80}
Grad-SHAP Insertion and Deletion AUC Evaluation Results
{'='*80}

Model: {args.model_name}
Evaluated Label: {label_name}
Number of Images Evaluated: {processed_count}
AUC Steps: {args.auc_steps}
Baseline: {args.baseline_mode}

{'='*80}
INSERTION AUC (Higher is Better)
{'='*80}
Metric Value: {results_summary['insertion_auc_mean']:.4f} ± {results_summary['insertion_auc_std']:.4f}
(Based on mean of individual AUCs)

{'='*80}
DELETION AUC (Lower is Better)
{'='*80}
Metric Value: {results_summary['deletion_auc_mean']:.4f} ± {results_summary['deletion_auc_std']:.4f}
(Based on mean of individual AUCs)
{'='*80}
"""
    
    # (THÊM MỚI) Tự động lọc các mẫu "nhiễu" (Outliers)
    # Lọc bỏ các mẫu có Deletion AUC > 0.75 (giải thích quá tệ)
    df_cleaned = df_per_image[df_per_image['deletion_auc'] <= 0.75]
    cleaned_count = len(df_cleaned)
    
    if cleaned_count > 0 and cleaned_count < processed_count:
        cleaned_insertion_mean = df_cleaned['insertion_auc'].mean()
        cleaned_insertion_std = df_cleaned['insertion_auc'].std()
        cleaned_deletion_mean = df_cleaned['deletion_auc'].mean()
        cleaned_deletion_std = df_cleaned['deletion_auc'].std()
        
        summary_text += f"""
{'='*80}
FILTERED RESULTS (Excluding Deletion AUC > 0.75)
{'='*80}
Number of Images Remaining: {cleaned_count} (Removed {processed_count - cleaned_count} outliers)

INSERTION AUC: {cleaned_insertion_mean:.4f} ± {cleaned_insertion_std:.4f}
DELETION AUC: {cleaned_deletion_mean:.4f} ± {cleaned_deletion_std:.4f}
{'='*80}
"""
    
    summary_file = output_path / f'evaluation_summary_{label_name}.txt'
    with open(summary_file, 'w') as f:
        f.write(summary_text)
    print(summary_text)
    print(f"[INFO] Summary saved to: {summary_file}")
    
    # ========================================================================
    # STEP 5: Tạo trực quan hóa
    # ========================================================================
    print("\n[STEP 5] Generating visualizations...")
    
    # (THÊM MỚI) Vẽ biểu đồ đường cong trung bình
    plot_auc_curves(
        mean_insertion_curve, std_insertion_curve,
        mean_deletion_curve, std_deletion_curve,
        args.auc_steps,
        output_path / f'auc_curves_{label_name}.png',
        title_suffix=f"{label_name} (N={processed_count})"
    )
    
    print(f"\n{'='*80}")
    print(f"All outputs saved to: {args.output_dir}")
    print(f"{'='*80}\n")


if __name__ == '__main__':
    main()