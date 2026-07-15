#!/usr/bin/env python3
"""
Generate combined XAI visualizations for BRISC2025.

Produces a 5-panel image per sample:
  Original | GT Mask | Grad-CAM (IoU) | SHAP pos (IoU) | SHAM (IoU)

Params from best.txt + pointing_game_sham.py (ConvNeXt, BRISC2025):
  alpha=0.7, iou_threshold=0.5, gamma=0.9,
  denoise_threshold=0.0, num_background=8

Usage:
    uv run python src/pipelines/metrics/brisc2025/generate_xai_combined.py \\
        --num_images 10 --device cuda:1
"""

import argparse
import gc
import random
import sys
from pathlib import Path

import cv2
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision.transforms as transforms
from tqdm import tqdm

matplotlib.use("Agg")

sys.path.append(str(Path(__file__).resolve().parent.parent.parent.parent.parent))

from src.core.model import get_target_layer, load_model
from src.core.sham import (
    calculate_gradcam,
    calculate_sham,
    create_sham_explainer,
)
from src.utils.io_utils import load_config
from src.utils.visualization import create_heatmap_overlay

# ---------------------------------------------------------------------------
# Project root
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent.parent

# Frozen params from best.txt (ConvNeXt, BRISC2025)
_ALPHA         = 0.7
_IOU_THRESHOLD = 0.5   # binarize threshold for IoU computation
_GAMMA         = 0.9
_DENOISE       = 0.0
_NUM_BG        = 8

CLASS_NAMES = {0: "glioma", 1: "meningioma", 2: "pituitary", 3: "no_tumor"}


# ---------------------------------------------------------------------------
# BRISC helpers  (mirrors pointing_game_sham.py / evaluate_fidelity.py)
# ---------------------------------------------------------------------------

def infer_brisc_class_from_name(img_path: Path) -> str:
    fname = img_path.name
    if "_gl_" in fname:
        return "glioma"
    if "_me_" in fname:
        return "meningioma"
    if "_pi_" in fname:
        return "pituitary"
    if "_no_" in fname:
        return "no_tumor"
    return "unknown"


def collect_brisc_samples(
    dataset_config: dict, num_images: int, seed: int, target_class: int

) -> list[tuple[str, str]]:
    """Return (image_path, mask_path) pairs for tumor classes with valid masks."""
    seg_path = Path(dataset_config["segmentation_path"])
    imgs_dir  = seg_path / "test" / "images"
    masks_dir = seg_path / "test" / "masks"

    pairs = []
    for img_path in sorted(imgs_dir.glob("*.jpg")):
        cls = infer_brisc_class_from_name(img_path)
        if cls == "unknown":
            continue
        
        # map target_class to eval_class name for filtering
        target_name = CLASS_NAMES.get(target_class, "all")
        
        # Đặc biệt xử lý no_tumor: lấy từ classification_task thay vì segmentation_task
        if target_name == "no_tumor":
            cls_test_dir = seg_path.parent / "classification_task" / "test" / "no_tumor"
            if cls_test_dir.exists():
                for img_path in sorted(cls_test_dir.glob("*.jpg")):
                    # Trả về ("", mask_path) với mask_path="none" để script sau tự hiểu tạo mask rỗng
                    pairs.append((str(img_path), "none"))
            break
            
        if target_name != "all" and cls != target_name:
            continue
            
        mask_path = masks_dir / f"{img_path.stem}.png"
        if mask_path.exists():
            pairs.append((str(img_path), str(mask_path)))

    if not pairs:
        raise RuntimeError(f"No BRISC samples found for target_class={target_class} ({target_name})")

    return random.Random(seed).sample(pairs, min(num_images, len(pairs)))


def collect_brisc_train_background(
    dataset_config: dict, num_background: int, seed: int, transform
) -> torch.Tensor:
    """Collect background tensors from the train split classification task."""
    cls_path = Path(dataset_config.get("classification_path",
                    dataset_config["data_root"] + "/classification_task"))
    train_path = cls_path / "train"

    all_paths = []
    for cls_name in ["glioma", "meningioma", "pituitary", "no_tumor"]:
        cls_dir = train_path / cls_name
        if cls_dir.exists():
            all_paths.extend(sorted(cls_dir.glob("*.jpg")))

    chosen = random.Random(seed).sample(
        [str(p) for p in all_paths],
        min(num_background, len(all_paths))
    )
    tensors = []
    for path in chosen:
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            continue
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        tensors.append(transform(img_rgb))

    return torch.stack(tensors)


# ---------------------------------------------------------------------------
# SHAP with CPU fallback
# ---------------------------------------------------------------------------

def calculate_shap_with_cpu_fallback(
    explainer, img_tensor: torch.Tensor, pred_class: int, device: torch.device
) -> tuple[np.ndarray, bool]:
    H, W = img_tensor.shape[-2], img_tensor.shape[-1]
    zero_map = np.zeros((H, W), dtype=np.float32)

    def _compute(tensor, expl):
        inp = tensor.clone().detach().requires_grad_(True)
        shap_vals = expl.shap_values(inp, nsamples=20)
        
        # Safe indexing: some explainers might return fewer classes than expected
        safe_class_idx = min(pred_class, shap_vals.shape[1] - 1)
        shv = shap_vals[0, safe_class_idx, :, :, :]
        hm = np.mean(shv, axis=2) if shv.ndim == 3 else shv
        return hm.astype(np.float32)

    try:
        hm = _compute(img_tensor, explainer)
        if np.abs(hm).max() < 1e-8:
            raise RuntimeError("all-zero")
        return hm, True
    except RuntimeError as e:
        if "CUDA out of memory" not in str(e) and "all-zero" not in str(e):
            print(f"  [WARN] SHAP error: {e}")
            return zero_map, False

    torch.cuda.empty_cache()

    try:
        print("  [INFO] SHAP OOM → retrying on CPU...")
        from src.core.sham import create_sham_explainer as _mk
        bg_cpu = explainer.data[0].cpu()
        cpu_expl = _mk(explainer.model, bg_cpu, torch.device("cpu"))
        hm = _compute(img_tensor.cpu(), cpu_expl)
        del cpu_expl
        return hm, True
    except Exception as e2:
        print(f"  [WARN] SHAP CPU fallback failed: {e2}")
        return zero_map, False


# ---------------------------------------------------------------------------
# IoU  (binarize threshold = 0.5 from best.txt, ConvNeXt)
# ---------------------------------------------------------------------------

def compute_iou(heatmap: np.ndarray, mask_np, threshold: float = _IOU_THRESHOLD) -> float:
    if mask_np is None or mask_np.sum() == 0:
        return float("nan")
    h_min, h_max = heatmap.min(), heatmap.max()
    if h_max - h_min < 1e-6:
        return 0.0
    h_norm = (heatmap - h_min) / (h_max - h_min)
    h_bin  = (h_norm >= threshold).astype(np.uint8)
    gt_bin = (mask_np > 0).astype(np.uint8)
    inter  = np.logical_and(h_bin, gt_bin).sum()
    union  = np.logical_or(h_bin, gt_bin).sum()
    return float(inter / union) if union > 0 else 0.0


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

def denormalize_image(
    tensor: torch.Tensor,
    mean=(0.485, 0.456, 0.406),
    std=(0.229, 0.224, 0.225),
) -> np.ndarray:
    t = tensor.squeeze(0).cpu().numpy()
    for c in range(3):
        t[c] = t[c] * std[c] + mean[c]
    return np.clip(np.transpose(t, (1, 2, 0)), 0, 1)


def save_combined_visualization(
    image_id: str,
    original_np: np.ndarray,
    mask_np,
    heatmap_gc: np.ndarray,
    heatmap_shap: np.ndarray,
    heatmap_sham: np.ndarray,
    gt_label: str,
    pred_label: str,
    output_path: Path,
    iou_threshold: float = _IOU_THRESHOLD,
):
    """5-panel: Original | GT Mask | Grad-CAM | SHAP(pos) | SHAM — with IoU@threshold titles."""

    def fmt(v: float) -> str:
        return f"IoU={v:.3f}" if not np.isnan(v) else "IoU=N/A"

    iou_gc   = compute_iou(heatmap_gc,                  mask_np, threshold=iou_threshold)
    iou_shap = compute_iou(np.maximum(heatmap_shap, 0), mask_np, threshold=iou_threshold)
    iou_sham = compute_iou(heatmap_sham,                mask_np, threshold=iou_threshold)

    orig_u8 = (original_np * 255).astype(np.uint8)

    # GT Mask overlay (semi-transparent red)
    if mask_np is not None and mask_np.sum() > 0:
        mask_rgb = np.zeros_like(orig_u8, dtype=np.float32)
        mask_rgb[:, :, 0] = mask_np
        gt_panel = (np.clip((1 - 0.5) * original_np + 0.5 * mask_rgb, 0, 1) * 255).astype(np.uint8)
    else:
        gt_panel = orig_u8.copy()

    gc_overlay   = create_heatmap_overlay(original_np, heatmap_gc,  alpha=0.45)
    shap_overlay = create_heatmap_overlay(
        original_np, np.maximum(heatmap_shap, 0),
        colormap=cv2.COLORMAP_TURBO, alpha=0.50,
    )
    sham_overlay = create_heatmap_overlay(original_np, heatmap_sham, alpha=0.45)

    panels = [orig_u8, gt_panel, gc_overlay, shap_overlay, sham_overlay]
    titles = [
        f"Original\n[{gt_label}]",
        "GT Mask",
        f"Grad-CAM\n{fmt(iou_gc)}",
        f"SHAP \n{fmt(iou_shap)}",
        f"SHAM\n{fmt(iou_sham)}",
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
# Main
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate combined XAI visualizations for BRISC2025"
    )
    parser.add_argument("--dataset_config", type=str,
                        default="configs/datasets/brisc2025.yaml")
    parser.add_argument("--model_config", type=str,
                        default="configs/model.yaml")
    parser.add_argument("--num_images", type=int, default=10)
    parser.add_argument("--target_class", type=int, default=1,
                        help="Target class index (0: glioma, 1: meningioma, 2: pituitary, 3: no_tumor)")
    # Frozen from best.txt (ConvNeXt, BRISC2025)
    parser.add_argument("--alpha", type=float, default=_ALPHA,
                        help="SHAM blending weight — optimized: 0.7 (ConvNeXt)")
    parser.add_argument("--gamma", type=float, default=_GAMMA,
                        help="SHAM gamma — frozen: 0.9")
    parser.add_argument("--iou_threshold", type=float, default=_IOU_THRESHOLD,
                        help="Binarize threshold for IoU — optimized: 0.5 (ConvNeXt)")
    parser.add_argument("--num_background", type=int, default=_NUM_BG,
                        help="SHAP background samples — matches pointing_game_sham.py: 8")
    parser.add_argument("--device", type=str, default="cuda:1")
    parser.add_argument("--seed", type=int, default=None,
                        help="Random seed. None = new samples each run")
    parser.add_argument("--output_dir", type=str, default=None)
    return parser.parse_args()


def main():
    args = parse_args()

    seed = args.seed if args.seed is not None else random.randint(0, 99999)
    print(f"[INFO] Seed: {seed}")

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"[INFO] Device: {device}")
    if device.type == "cuda":
        idx = device.index or 0
        total = torch.cuda.get_device_properties(idx).total_memory / 1e9
        free  = (torch.cuda.get_device_properties(idx).total_memory
                 - torch.cuda.memory_allocated(idx)) / 1e9
        print(f"[INFO] GPU {idx}: {total:.1f} GB total, ~{free:.1f} GB free")

    dataset_cfg = load_config(str(PROJECT_ROOT / args.dataset_config))
    model_cfg   = load_config(str(PROJECT_ROOT / args.model_config))

    norm = dataset_cfg.get("normalization", {})
    mean = norm.get("mean", [0.485, 0.456, 0.406])
    std  = norm.get("std",  [0.229, 0.224, 0.225])

    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])

    output_dir = PROJECT_ROOT / (args.output_dir or "results/brisc2025/xai_visualizations_debug")
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] Output directory: {output_dir}")

    # Collect samples
    print(f"[INFO] Collecting samples for class {args.target_class}...")
    pairs = collect_brisc_samples(
        dataset_cfg, num_images=args.num_images, seed=seed, target_class=args.target_class
    )
    print(f"[INFO] Selected {len(pairs)} samples (class={args.target_class})")

    # Load model
    weights_path = str(PROJECT_ROOT / model_cfg["weights"]["brisc2025_best"])
    print(f"[INFO] Loading model from {weights_path}")
    model = load_model(
        model_name=model_cfg["model_name"],
        num_classes=dataset_cfg["num_classes"],
        weights_path=weights_path,
        device=str(device),
    )
    model.eval()
    target_layer = get_target_layer(model, model_cfg["model_name"])

    # SHAP background (n=8, from train classification split)
    print(f"[INFO] Building SHAP background (n={args.num_background})...")
    bg_tensor = collect_brisc_train_background(
        dataset_cfg, num_background=args.num_background, seed=seed, transform=transform
    ).to(device)
    explainer = create_sham_explainer(model, bg_tensor, device)
    print("[INFO] SHAP explainer initialized")

    print(f"[INFO] alpha={args.alpha}  gamma={args.gamma}  "
          f"denoise=0.0  iou_threshold={args.iou_threshold}")

    for img_path_str, mask_path_str in tqdm(pairs, desc="Generating combined XAI"):
        img_path = Path(img_path_str)
        img_id   = img_path.stem
        gt_label = infer_brisc_class_from_name(img_path)

        # Load image
        img_bgr = cv2.imread(img_path_str, cv2.IMREAD_COLOR)
        if img_bgr is None:
            print(f"  [WARN] Cannot read {img_path_str}")
            continue
        img_rgb    = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        img_tensor = transform(img_rgb).unsqueeze(0).to(device)

        # Load mask
        if mask_path_str == "none":
            # For no_tumor, GT mask is completely empty (all 0s)
            mask_np = np.zeros((224, 224), dtype=np.float32)
        else:
            mask_raw = cv2.imread(mask_path_str, cv2.IMREAD_GRAYSCALE)
            if mask_raw is not None:
                mask_resized = cv2.resize(mask_raw, (224, 224), interpolation=cv2.INTER_NEAREST)
                mask_np = (mask_resized > 0).astype(np.float32)
            else:
                mask_np = None

        # Model prediction
        with torch.no_grad():
            logits   = model(img_tensor)
            probs    = torch.softmax(logits, dim=1).cpu().numpy()[0]
        pred_class = int(np.argmax(probs))
        pred_label = CLASS_NAMES.get(pred_class, str(pred_class))

        # Heatmaps
        heatmap_gc = calculate_gradcam(model, img_tensor, pred_class, target_layer, device)

        heatmap_shap, shap_ok = calculate_shap_with_cpu_fallback(
            explainer, img_tensor, pred_class, device
        )
        if not shap_ok:
            print(f"  [WARN] {img_id}: SHAP failed → SHAM uses GradCAM only (alpha=1.0)")

        heatmap_sham = calculate_sham(
            heatmap_gc, heatmap_shap,
            alpha=args.alpha if shap_ok else 1.0,
            gamma=args.gamma,
            denoise_threshold=0.0,          # no denoising (as in pointing_game_sham.py)
        )

        original_np = denormalize_image(img_tensor.cpu(), mean=mean, std=std)

        out_path = output_dir / f"{img_id}_combined.png"
        save_combined_visualization(
            image_id=img_id,
            original_np=original_np,
            mask_np=mask_np,
            heatmap_gc=heatmap_gc,
            heatmap_shap=heatmap_shap,
            heatmap_sham=heatmap_sham,
            gt_label=gt_label,
            pred_label=pred_label,
            output_path=out_path,
            iou_threshold=args.iou_threshold,
        )

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(f"\n[DONE] Saved {len(pairs)} combined images to: {output_dir}")


if __name__ == "__main__":
    main()
