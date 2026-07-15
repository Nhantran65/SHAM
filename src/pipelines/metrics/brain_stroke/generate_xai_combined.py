"""
generate_xai_combined.py
────────────────────────
Generate combined XAI visualizations for brain_stroke dataset.

Each output image contains 5 panels:
    Original | GT Mask Overlay | Grad-CAM | SHAP | SHAM

Output folder: results/<dataset>/xai_visualizations_debug/

Usage (brain_stroke, default):
    uv run python src/pipelines/generate_xai_combined.py

Usage with args:
    uv run python src/pipelines/generate_xai_combined.py \\
        --dataset brain_stroke \\
        --num_images 10 \\
        --alpha 0.5 \\
        --device cuda:1
"""

import sys
import argparse
import warnings
import gc
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torchvision.transforms as transforms
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.io_utils import load_config
from src.core.model import load_model
from src.core.sham import (
    get_target_layer_for_model,
    calculate_raw_heatmaps,
    calculate_sham,
    create_sham_explainer,
)
from src.utils.visualization import create_heatmap_overlay, denormalize_image


# ---------------------------------------------------------------------------
# Dataset loaders
# ---------------------------------------------------------------------------

def load_brain_stroke_samples(project_root: Path, num_images: int, target_class: int = 1, seed: int = 42):
    """
    Load samples from brain_stroke external_test set.
    Loads samples matching the target_class.

    Returns list of dicts:
        { image_path, mask_path, label, image_id }
    """
    ext_test = project_root / "datasets/brain_stroke/external_test"
    labels_csv = ext_test / "labels.csv"
    images_dir = ext_test / "images"
    masks_dir = ext_test / "masks"

    df = pd.read_csv(labels_csv)
    target_df = df[df["Stroke"] == target_class].copy()

    rng = np.random.default_rng(seed)
    target_ids = target_df["image_id"].astype(str).tolist()
    chosen = rng.choice(target_ids, size=min(num_images, len(target_ids)), replace=False)

    samples = []
    for img_id in chosen:
        img_path = images_dir / f"{img_id}.png"
        mask_path = masks_dir / f"{img_id}.png"
        if not img_path.exists():
            print(f"  [WARN] Image not found: {img_path}")
            continue
        samples.append({
            "image_path": img_path,
            "mask_path": mask_path if mask_path.exists() else None,
            "label": target_class,
            "image_id": img_id,
        })
    return samples



def load_background_tensors(samples, transform, device, n_bg=8, seed=42):
    """Load a small set of background tensors for SHAP.
    n_bg=8 matches pointing_game_sham.py (line 286).
    """
    rng = np.random.default_rng(seed)
    indices = rng.choice(len(samples), size=min(n_bg, len(samples)), replace=False)
    tensors = []
    for idx in indices:
        s = samples[idx]
        img = cv2.imread(str(s["image_path"]), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        img_rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        tensors.append(transform(img_rgb))
    return torch.stack(tensors).to(device)


def calculate_shap_with_cpu_fallback(explainer, img_tensor, pred_class, device):
    """
    Compute SHAP heatmap. Nếu CUDA OOM, tự động fallback sang CPU.
    Trả về (heatmap, shap_ok) - shap_ok=False nếu vẫn fail sau fallback.
    """
    from src.core.sham import calculate_shap
    heatmap = calculate_shap(explainer, img_tensor, pred_class, device)
    shap_ok = heatmap.max() > 1e-6

    if not shap_ok:
        # OOM hoặc zero result → thử lại trên CPU
        print("  [INFO] SHAP trả về zero (CUDA OOM?), thử fallback CPU...")
        try:
            cpu = torch.device("cpu")
            img_cpu = img_tensor.cpu()
            heatmap = calculate_shap(explainer, img_cpu, pred_class, cpu)
            shap_ok = heatmap.max() > 1e-6
            if shap_ok:
                print("  [INFO] SHAP CPU fallback thành công.")
            else:
                print("  [WARN] SHAP CPU fallback cũng trả về zero.")
        except Exception as e:
            print(f"  [WARN] SHAP CPU fallback thất bại: {e}")

    return heatmap, shap_ok


# ---------------------------------------------------------------------------
# Visualization helper
# ---------------------------------------------------------------------------

CLASS_NAMES_BRAIN_STROKE = {0: "Normal", 1: "Bleeding", 2: "Ischemia"}
BINARY_NAMES = {0: "No Stroke", 1: "Stroke"}


def compute_iou(heatmap: np.ndarray, mask_np, threshold: float = 0.5) -> float:
    """
    Tính IoU giữa binary heatmap (sau threshold) và GT mask.
    Heatmap được normalize [0,1] rồi threshold để tạo binary map.
    Trả về NaN nếu không có mask hoặc mask rỗng.
    """
    if mask_np is None or mask_np.sum() == 0:
        return float("nan")
    h_min, h_max = heatmap.min(), heatmap.max()
    if h_max - h_min < 1e-6:
        return 0.0
    h_norm = (heatmap - h_min) / (h_max - h_min)
    h_binary = (h_norm >= threshold).astype(np.uint8)
    gt_binary = (mask_np > 0).astype(np.uint8)
    intersection = np.logical_and(h_binary, gt_binary).sum()
    union = np.logical_or(h_binary, gt_binary).sum()
    return float(intersection / union) if union > 0 else 0.0


def save_combined_visualization(
    image_id: str,
    original_np: np.ndarray,          # (H, W, 3) float [0,1]
    mask_np: np.ndarray | None,        # (H, W) binary float, or None
    heatmap_gc: np.ndarray,            # (H, W)
    heatmap_shap: np.ndarray,          # (H, W)
    heatmap_sham: np.ndarray,          # (H, W)
    gt_label: str,
    pred_label: str,
    output_path: Path,
    iou_threshold: float = 0.5,
):
    """Save a 5-panel combined image: Original | GT Mask | Grad-CAM | SHAP | SHAM.
    IoU@0.5 is computed per method and shown in each panel title.
    """

    def fmt_iou(v: float) -> str:
        return f"IoU={v:.3f}" if not np.isnan(v) else "IoU=N/A"

    iou_gc   = compute_iou(heatmap_gc,                  mask_np, threshold=iou_threshold)
    iou_shap = compute_iou(np.maximum(heatmap_shap, 0), mask_np, threshold=iou_threshold)
    iou_sham = compute_iou(heatmap_sham,                mask_np, threshold=iou_threshold)

    # Build panels
    orig_uint8 = (original_np * 255).astype(np.uint8)

    # GT Mask overlay panel (semi-transparent red)
    if mask_np is not None and mask_np.sum() > 0:
        mask_rgb = np.zeros_like(orig_uint8, dtype=np.float32)
        mask_rgb[:, :, 0] = mask_np  # red channel
        gt_panel = ((1 - 0.5) * original_np + 0.5 * mask_rgb)
        gt_panel = (np.clip(gt_panel, 0, 1) * 255).astype(np.uint8)
    else:
        gt_panel = orig_uint8.copy()

    gc_overlay   = create_heatmap_overlay(original_np, heatmap_gc, alpha=0.45)
    # SHAP: positive-only + TURBO colormap (higher contrast than HOT for sparse maps)
    shap_overlay = create_heatmap_overlay(
        original_np, np.maximum(heatmap_shap, 0),
        colormap=cv2.COLORMAP_TURBO, alpha=0.50
    )
    sham_overlay = create_heatmap_overlay(original_np, heatmap_sham, alpha=0.45)

    panels = [orig_uint8, gt_panel, gc_overlay, shap_overlay, sham_overlay]
    titles = [
        f"Original\n[{gt_label}]",
        "GT Mask",
        f"Grad-CAM\n{fmt_iou(iou_gc)}",
        f"SHAP \n{fmt_iou(iou_shap)}",
        f"SHAM\n{fmt_iou(iou_sham)}",
    ]

    fig, axes = plt.subplots(1, 5, figsize=(22, 4.8))
    for ax, panel, title in zip(axes, panels, titles):
        ax.imshow(panel)
        ax.set_title(title, fontsize=9.5, fontweight="bold")
        ax.axis("off")

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)



# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run_brain_stroke(args):
    config = load_config(str(PROJECT_ROOT / "configs/datasets/brain_stroke.yaml"))
    model_config = load_config(str(PROJECT_ROOT / "configs/model.yaml"))

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"[INFO] Device: {device}")
    if device.type == "cuda":
        idx = device.index if device.index is not None else 0
        total_mem = torch.cuda.get_device_properties(idx).total_memory / 1e9
        free_mem = (torch.cuda.get_device_properties(idx).total_memory
                    - torch.cuda.memory_allocated(idx)) / 1e9
        print(f"[INFO] GPU {idx}: {total_mem:.1f} GB total, ~{free_mem:.1f} GB free")

    # Transform (same as training)
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=config["normalization"]["mean"],
            std=config["normalization"]["std"],
        ),
    ])

    # Load samples
    samples = load_brain_stroke_samples(
        PROJECT_ROOT, 
        num_images=args.num_images, 
        target_class=args.target_class, 
        seed=args.seed
    )
    print(f"[INFO] Loaded {len(samples)} samples for class {args.target_class}")

    # Load model
    weights_path = PROJECT_ROOT / model_config["weights"]["brain_stroke_best"]
    print(f"[INFO] Loading model from {weights_path}")
    model = load_model(
        model_name=model_config["model_name"],
        num_classes=config["num_classes"],
        weights_path=str(weights_path),
        device=str(device),
    )
    model.eval()

    target_layer = get_target_layer_for_model(model, model_config["model_name"])

    # Background for SHAP
    print("[INFO] Building SHAP background...")
    bg_tensors = load_background_tensors(samples, transform, device, n_bg=10, seed=args.seed)
    explainer = create_sham_explainer(model, bg_tensors, device)

    output_dir = PROJECT_ROOT / (args.output_dir or "results/brain_stroke/xai_visualizations_debug")
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] Output directory: {output_dir}")

    alpha = args.alpha
    print(f"[INFO] SHAM alpha={alpha}")

    for sample in tqdm(samples, desc="Generating combined XAI"):
        img_id = sample["image_id"]
        label = sample["label"]

        # Load & preprocess image
        img_bgr = cv2.imread(str(sample["image_path"]), cv2.IMREAD_GRAYSCALE)
        if img_bgr is None:
            print(f"  [WARN] Cannot load image: {sample['image_path']}")
            continue
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_GRAY2RGB)
        img_tensor = transform(img_rgb).unsqueeze(0).to(device)

        # Load mask
        mask_np = None
        if sample["mask_path"] is not None:
            mask_raw = cv2.imread(str(sample["mask_path"]), cv2.IMREAD_GRAYSCALE)
            if mask_raw is not None:
                mask_resized = cv2.resize(mask_raw, (224, 224), interpolation=cv2.INTER_NEAREST)
                mask_np = (mask_resized > 0).astype(np.float32)

        # Model prediction
        with torch.no_grad():
            logits = model(img_tensor)
            probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
        pred_class = int(np.argmax(probs))

        # Determine binary class label for brain_stroke (Normal=0, else Stroke)
        pred_binary = BINARY_NAMES[0] if pred_class == 0 else BINARY_NAMES[1]
        gt_name = BINARY_NAMES[label]

        # Heatmaps
        from src.core.sham import calculate_gradcam
        heatmap_gc = calculate_gradcam(model, img_tensor, pred_class, target_layer, device)
        heatmap_shap, shap_ok = calculate_shap_with_cpu_fallback(
            explainer, img_tensor, pred_class, device
        )
        # Nếu SHAP fail hoàn toàn, SHAM dùng GradCAM 100% để không bị blank
        effective_alpha = alpha if shap_ok else 1.0
        if not shap_ok:
            print(f"  [WARN] ID {img_id}: SHAP fail → SHAM dùng GradCAM (alpha=1.0)")
        heatmap_sham = calculate_sham(heatmap_gc, heatmap_shap, alpha=effective_alpha, gamma=0.9)

        # Denormalize original image
        original_np = denormalize_image(img_tensor.cpu())

        # Save combined visualization
        out_path = output_dir / f"{img_id}_combined.png"
        save_combined_visualization(
            image_id=img_id,
            original_np=original_np,
            mask_np=mask_np,
            heatmap_gc=heatmap_gc,
            heatmap_shap=heatmap_shap,
            heatmap_sham=heatmap_sham,
            gt_label=gt_name,
            pred_label=pred_binary,
            output_path=out_path,
            iou_threshold=args.iou_threshold,
        )

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(f"\n[DONE] Saved {len(samples)} combined images to: {output_dir}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate combined XAI visualizations (Grad-CAM + SHAP + SHAM) per sample."
    )
    parser.add_argument(
        "--dataset", type=str, default="brain_stroke",
        choices=["brain_stroke"],
        help="Dataset to run on (default: brain_stroke; more datasets coming soon)"
    )
    parser.add_argument(
        "--num_images", type=int, default=10,
        help="Total number of images to visualize (default: 10)"
    )
    parser.add_argument(
        "--target_class", type=int, default=1,
        help="Class index to load samples for (0=Normal, 1=Stroke, default: 1)"
    )
    parser.add_argument(
        "--alpha", type=float, default=0.5,
        help="SHAM alpha (Grad-CAM weight, default: 0.5 for brain_stroke)"
    )
    parser.add_argument(
        "--iou_threshold", type=float, default=0.5,
        help="Binarize threshold for IoU titles (default: 0.5)"
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for reproducibility (default: 42)"
    )
    parser.add_argument(
        "--output_dir", type=str, default=None,
        help="Output directory relative to project root"
    )
    parser.add_argument(
        "--device", type=str, default="cuda:1",
        help="Device to run on: cuda:0, cuda:1, cpu, auto (default: cuda:1)"
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.dataset == "brain_stroke":
        run_brain_stroke(args)
    else:
        raise NotImplementedError(f"Dataset '{args.dataset}' not yet supported in this script.")
