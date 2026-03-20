import os
import sys
import argparse
import random
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torchvision.transforms as transforms
from tqdm import tqdm

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.io_utils import load_config
from src.core.model import load_model
from src.core.sham import (
    get_target_layer_for_model,
    calculate_gradcam,
    calculate_shap,
    calculate_sham,
    create_sham_explainer,
)
from src.metrics.iou import calculate_iou


def load_brain_stroke_samples(num_images: int, target_class: int = 1, seed: int = 42):
    """
    Load samples matching the target_class from external_test set.
    Logic copied from generate_xai_combined.py
    """
    ext_test = PROJECT_ROOT / "datasets/brain_stroke/external_test"
    labels_csv = ext_test / "labels.csv"
    images_dir = ext_test / "images"
    masks_dir = ext_test / "masks"

    if not labels_csv.exists():
        raise FileNotFoundError(f"Labels CSV not found: {labels_csv}")

    df = pd.read_csv(labels_csv)
    # 0: Normal, 1: Stroke (Bleeding + Ischemia)
    target_df = df[df["Stroke"] == target_class].copy()

    rng = np.random.default_rng(seed)
    target_ids = target_df["image_id"].astype(str).tolist()
    chosen = rng.choice(target_ids, size=min(num_images, len(target_ids)), replace=False)

    samples = []
    for img_id in chosen:
        img_path = images_dir / f"{img_id}.png"
        mask_path = masks_dir / f"{img_id}.png"
        if not img_path.exists():
            continue
        samples.append({
            "image_path": str(img_path),
            "mask_path": str(mask_path) if mask_path.exists() else None,
            "label": target_class,
            "image_id": img_id,
        })
    return samples


def load_background_tensors(samples, transform, device, n_bg=8, seed=42):
    """Load a background set for SHAP. Logic from generate_xai_combined.py"""
    rng = np.random.default_rng(seed)
    indices = rng.choice(len(samples), size=min(n_bg, len(samples)), replace=False)
    tensors = []
    for idx in indices:
        s = samples[idx]
        img = cv2.imread(s["image_path"], cv2.IMREAD_GRAYSCALE)
        if img is None: continue
        img_rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        tensors.append(transform(img_rgb))
    return torch.stack(tensors).to(device)


def calculate_shap_with_cpu_fallback(explainer, img_tensor, pred_class, device):
    """Compute SHAP with CPU fallback. Logic from generate_xai_combined.py"""
    try:
        heatmap = calculate_shap(explainer, img_tensor, pred_class, device)
        if heatmap.max() > 1e-6:
            return heatmap, True
    except Exception as e:
        print(f"  [WARN] SHAP GPU fail: {e}")

    try:
        print("  [INFO] Attempting SHAP CPU fallback...")
        cpu = torch.device("cpu")
        img_cpu = img_tensor.cpu()
        heatmap = calculate_shap(explainer, img_cpu, pred_class, cpu)
        return heatmap, heatmap.max() > 1e-6
    except Exception as e:
        print(f"  [ERROR] SHAP CPU fallback failed: {e}")
        return np.zeros((224, 224), dtype=np.float32), False


def main():
    parser = argparse.ArgumentParser(description='Brain Stroke IoU Evaluation')
    parser.add_argument('--num_images', type=int, default=50)
    parser.add_argument('--target_class', type=int, default=1, help='0: Normal, 1: Stroke')
    parser.add_argument('--alpha', type=float, default=0.5)
    parser.add_argument('--threshold', type=float, default=0.5)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--output_dir', type=str, default=None, help='Output directory for results')
    args = parser.parse_args()

    # Configs
    dataset_cfg = load_config(str(PROJECT_ROOT / "configs/datasets/brain_stroke.yaml"))
    model_cfg = load_config(str(PROJECT_ROOT / "configs/model.yaml"))
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    gamma = float(model_cfg.get('sham', {}).get('gamma_correction', 0.9))

    # Output Dir
    if args.output_dir:
        out_dir = Path(args.output_dir)
    else:
        out_dir = PROJECT_ROOT / f"results/brain_stroke/iou_evaluation/test"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Transform
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=dataset_cfg["normalization"]["mean"], 
                             std=dataset_cfg["normalization"]["std"]),
    ])

    # Load Samples
    samples = load_brain_stroke_samples(args.num_images, args.target_class, args.seed)
    print(f"[INFO] Evaluating {len(samples)} samples for class {args.target_class} (Stroke={args.target_class==1})")

    # Load Model
    weights_path = PROJECT_ROOT / model_cfg["weights"]["brain_stroke_best"]
    model = load_model(
        model_name=model_cfg['model_name'], 
        num_classes=dataset_cfg['num_classes'],
        weights_path=str(weights_path), 
        device=str(device)
    )
    model.eval()
    target_layer = get_target_layer_for_model(model, model_cfg['model_name'])

    # SHAP Background
    bg_tensors = load_background_tensors(samples, transform, device, n_bg=10, seed=args.seed)
    explainer = create_sham_explainer(model, bg_tensors, device)
    print(f"[INFO] SHAP explainer initialized with {len(bg_tensors)} samples.")

    # Loop
    results = {'gradcam': [], 'shap': [], 'sham': []}
    
    for sample in tqdm(samples, desc="Evaluating"):
        img_id = sample["image_id"]
        
        # Preprocess
        img_gray = cv2.imread(sample["image_path"], cv2.IMREAD_GRAYSCALE)
        img_rgb = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2RGB)
        img_tensor = transform(img_rgb).unsqueeze(0).to(device)

        # Mask
        mask_np = None
        if sample["mask_path"]:
            mask_raw = cv2.imread(sample["mask_path"], cv2.IMREAD_GRAYSCALE)
            if mask_raw is not None:
                mask_resized = cv2.resize(mask_raw, (224, 224), interpolation=cv2.INTER_NEAREST)
                mask_np = (mask_resized > 0).astype(np.float32)
        
        if mask_np is None: continue

        # Prediction
        with torch.no_grad():
            pred_class = model(img_tensor).argmax(dim=1).item()

        # Heatmaps
        h_gc = calculate_gradcam(model, img_tensor, pred_class, target_layer, device)
        h_s, shap_ok = calculate_shap_with_cpu_fallback(explainer, img_tensor, pred_class, device)
        
        effective_alpha = args.alpha if shap_ok else 1.0
        h_sham = calculate_sham(h_gc, h_s, alpha=effective_alpha, gamma=gamma, denoise_threshold=0.0)

        # IoU
        results['gradcam'].append(calculate_iou(h_gc, mask_np, threshold=args.threshold))
        results['shap'].append(calculate_iou(np.maximum(h_s, 0), mask_np, threshold=args.threshold))
        results['sham'].append(calculate_iou(h_sham, mask_np, threshold=args.threshold))

    # Summary
    summary = {m: {'mean': float(np.mean(v)), 'std': float(np.std(v))} for m, v in results.items()}
    
    print("\n" + "="*40)
    print(f"Brain Stroke IoU Results (Target Class: {args.target_class})")
    print(f"Alpha: {args.alpha}, Threshold: {args.threshold}")
    print("="*40)
    for m, s in summary.items():
        print(f"{m.upper():<10}: {s['mean']:.4f} ± {s['std']:.4f}")
    print("="*40)

    json_path = out_dir / f"results_class_{args.target_class}.json"
    target_class_name = "Stroke" if args.target_class == 1 else "Normal"
    with open(json_path, 'w') as f:
        json.dump({
            'args': vars(args), 
            'target_class_name': target_class_name,
            'results': summary
        }, f, indent=4)
    print(f"[INFO] Results saved to {json_path}")


if __name__ == "__main__":
    main()
