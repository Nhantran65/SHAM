#!/usr/bin/env python3
"""
Generate combined XAI visualizations for BraTS2020.

Produces a 5-panel image per sample:
  Original | GT Mask | Grad-CAM (IoU) | SHAP pos (IoU) | SHAM (IoU)

Parameters match the frozen values from pointing_game_sham.py:
  alpha=0.5, gamma=0.9, denoise_threshold=0.0, num_background=8

Usage:
    uv run python src/pipelines/metrics/brats2020/generate_xai_combined.py \\
        --num_images 10 --device cuda:1
"""

import argparse
import gc
import random
import sys
from pathlib import Path

import cv2
import h5py
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision.transforms as transforms
from tqdm import tqdm

matplotlib.use("Agg")

sys.path.append(str(Path(__file__).resolve().parent.parent.parent.parent.parent))

from src.core.brats2020_loader import get_brats2020_dataloaders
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


# ---------------------------------------------------------------------------
# BraTS2020 HDF5 helpers  (same as pointing_game_sham.py)
# ---------------------------------------------------------------------------

def _normalize_to_uint8(image_2d: np.ndarray) -> np.ndarray:
    image_2d = image_2d.astype(np.float32)
    mn, mx = float(image_2d.min()), float(image_2d.max())
    if mx > mn:
        image_2d = (image_2d - mn) / (mx - mn)
    else:
        image_2d = np.zeros_like(image_2d, dtype=np.float32)
    return (image_2d * 255.0).clip(0, 255).astype(np.uint8)


def load_brats_image_rgb(h5_path: str, use_channel: int) -> np.ndarray:
    """Load one MRI channel from HDF5 and return (H,W,3) uint8 RGB."""
    with h5py.File(h5_path, "r") as f:
        image_4ch = f["image"][:]                    # (H, W, 4)
    gray = _normalize_to_uint8(image_4ch[:, :, use_channel])
    return np.stack([gray, gray, gray], axis=-1)


def load_brats_binary_mask(h5_path: str, target_size=(224, 224)) -> np.ndarray | None:
    """Load 3-channel mask, combine to binary (H,W) uint8."""
    try:
        with h5py.File(h5_path, "r") as f:
            mask_3ch = f["mask"][:]                  # (H, W, 3)
        if mask_3ch.ndim != 3:
            return None
        binary = (mask_3ch.sum(axis=2) > 0).astype(np.uint8)
        if binary.shape != target_size:
            binary = cv2.resize(binary, (target_size[1], target_size[0]),
                                interpolation=cv2.INTER_NEAREST)
        return (binary > 0).astype(np.uint8)
    except Exception:
        return None


def collect_brats_samples(
    dataset_config_path: str, split: str, num_images: int, target_class: int, seed: int
) -> list[str]:
    """Return list of HDF5 paths for samples matching target_class."""
    _, val_loader, test_loader = get_brats2020_dataloaders(
        dataset_config_path=dataset_config_path, batch_size=1, num_workers=4
    )
    dataset = {"val": val_loader.dataset, "test": test_loader.dataset}[split]
    df = dataset.df
    hdf5_dir = dataset.hdf5_dir

    target_df = df[df["target"] == target_class].copy()
    
    if target_class == 1:
        # Prefer slices that actually contain tumour pixels
        lesion_cols = {"label0_pxl_cnt", "label1_pxl_cnt", "label2_pxl_cnt"}
        if lesion_cols.issubset(set(target_df.columns)):
            target_df["tumor_pixels"] = (
                target_df["label0_pxl_cnt"] + target_df["label1_pxl_cnt"] + target_df["label2_pxl_cnt"]
            )
            target_df = target_df[target_df["tumor_pixels"] > 0]

    paths = []
    for _, row in target_df.iterrows():
        h5 = hdf5_dir / f"volume_{int(row['volume'])}_slice_{int(row['slice'])}.h5"
        if h5.exists():
            paths.append(str(h5))

    if len(paths) == 0:
        raise RuntimeError(f"No BraTS2020 samples found for class {target_class}.")

    return random.Random(seed).sample(paths, min(num_images, len(paths)))


def collect_brats_background(
    dataset_config_path: str, num_background: int, seed: int, use_channel: int,
    transform
) -> torch.Tensor:
    """Return stacked background tensor (N,3,H,W) on CPU."""
    train_loader, _, _ = get_brats2020_dataloaders(
        dataset_config_path=dataset_config_path, batch_size=1, num_workers=4
    )
    ds = train_loader.dataset
    hdf5_dir = ds.hdf5_dir
    all_paths = []
    for _, row in ds.df.iterrows():
        h5 = hdf5_dir / f"volume_{int(row['volume'])}_slice_{int(row['slice'])}.h5"
        if h5.exists():
            all_paths.append(str(h5))

    chosen = random.Random(seed).sample(all_paths, min(num_background, len(all_paths)))
    tensors = []
    for p in chosen:
        img_rgb = load_brats_image_rgb(p, use_channel)
        tensors.append(transform(img_rgb))
    return torch.stack(tensors)


# ---------------------------------------------------------------------------
# SHAP calculation with CPU fallback (same pattern as brain_stroke script)
# ---------------------------------------------------------------------------

def calculate_shap_with_cpu_fallback(
    explainer, img_tensor: torch.Tensor, pred_class: int, device: torch.device
) -> tuple[np.ndarray, bool]:
    """Try SHAP on device; fall back to CPU on OOM. Returns (heatmap, success)."""
    H, W = img_tensor.shape[-2], img_tensor.shape[-1]
    zero_map = np.zeros((H, W), dtype=np.float32)

    def _compute(tensor, expl):
        inp = tensor.clone().detach().requires_grad_(True)
        shap_vals = expl.shap_values(inp, nsamples=20)
        shv = shap_vals[0, pred_class, :, :, :]   # (H, W, C) or (H, W, 3)
        hm = np.mean(shv, axis=2) if shv.ndim == 3 else shv
        return hm.astype(np.float32)

    # --- Primary attempt (current device) ---
    try:
        hm = _compute(img_tensor, explainer)
        if np.abs(hm).max() < 1e-8:
            raise RuntimeError("SHAP map is all-zero")
        return hm, True
    except RuntimeError as e:
        if "CUDA out of memory" not in str(e) and "all-zero" not in str(e):
            print(f"  [WARN] SHAP error: {e}")
            return zero_map, False

    torch.cuda.empty_cache()

    # --- CPU fallback ---
    try:
        print("  [INFO] SHAP OOM → retrying on CPU...")
        from src.core.sham import create_sham_explainer as _mk_expl
        cpu_dev = torch.device("cpu")
        from src.core.model import load_model as _lm  # model already on device; re-wrap not needed
        # Rebuild explainer on CPU using existing background
        bg_cpu = explainer.data[0].cpu()
        model_cpu = explainer.model
        cpu_expl = create_sham_explainer(model_cpu, bg_cpu, cpu_dev)
        hm = _compute(img_tensor.cpu(), cpu_expl)
        del cpu_expl
        return hm, True
    except Exception as e2:
        print(f"  [WARN] SHAP CPU fallback failed: {e2}")
        return zero_map, False


# ---------------------------------------------------------------------------
# IoU helper
# ---------------------------------------------------------------------------

# IoU binarize threshold from optimization (best.txt): ConvNeXt threshold=0.4
_IOU_THRESHOLD = 0.4


def compute_iou(heatmap: np.ndarray, mask_np, threshold: float = _IOU_THRESHOLD) -> float:
    if mask_np is None or mask_np.sum() == 0:
        return float("nan")
    h_min, h_max = heatmap.min(), heatmap.max()
    if h_max - h_min < 1e-6:
        return 0.0
    h_norm = (heatmap - h_min) / (h_max - h_min)
    h_bin = (h_norm >= threshold).astype(np.uint8)
    gt_bin = (mask_np > 0).astype(np.uint8)
    inter = np.logical_and(h_bin, gt_bin).sum()
    union = np.logical_or(h_bin, gt_bin).sum()
    return float(inter / union) if union > 0 else 0.0


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

def denormalize_image(tensor: torch.Tensor, mean=(0.449, 0.449, 0.449),
                      std=(0.226, 0.226, 0.226)) -> np.ndarray:
    """Tensor (1,3,H,W) → numpy (H,W,3) float32 [0,1]."""
    t = tensor.squeeze(0).cpu().numpy()           # (3, H, W)
    for c in range(3):
        t[c] = t[c] * std[c] + mean[c]
    t = np.clip(t, 0, 1)
    return np.transpose(t, (1, 2, 0))             # (H, W, 3)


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
    """5-panel image: Original | GT Mask | Grad-CAM | SHAP(pos) | SHAM
    with per-panel IoU@0.5 shown in titles.
    """

    def fmt(v: float) -> str:
        return f"IoU={v:.3f}" if not np.isnan(v) else "IoU=N/A"

    iou_gc   = compute_iou(heatmap_gc,                  mask_np, threshold=iou_threshold)
    iou_shap = compute_iou(np.maximum(heatmap_shap, 0), mask_np, threshold=iou_threshold)
    iou_sham = compute_iou(heatmap_sham,                mask_np, threshold=iou_threshold)

    orig_uint8 = (original_np * 255).astype(np.uint8)

    # GT Mask overlay (semi-transparent red)
    if mask_np is not None and mask_np.sum() > 0:
        mask_rgb = np.zeros_like(orig_uint8, dtype=np.float32)
        mask_rgb[:, :, 0] = mask_np
        gt_panel = (np.clip((1 - 0.5) * original_np + 0.5 * mask_rgb, 0, 1) * 255).astype(np.uint8)
    else:
        gt_panel = orig_uint8.copy()

    gc_overlay   = create_heatmap_overlay(original_np, heatmap_gc, alpha=0.45)
    shap_overlay = create_heatmap_overlay(
        original_np, np.maximum(heatmap_shap, 0),
        colormap=cv2.COLORMAP_TURBO, alpha=0.50
    )
    sham_overlay = create_heatmap_overlay(original_np, heatmap_sham, alpha=0.45)

    panels = [orig_uint8, gt_panel, gc_overlay, shap_overlay, sham_overlay]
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
# Main pipeline
# ---------------------------------------------------------------------------

CLASS_NAMES = {0: "No Tumor", 1: "Has Tumor"}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate combined XAI visualizations for BraTS2020"
    )
    parser.add_argument("--dataset_config", type=str,
                        default="configs/datasets/brats2020.yaml")
    parser.add_argument("--model_config", type=str,
                        default="configs/model.yaml")
    parser.add_argument("--split", type=str, default="test",
                        choices=["val", "test"])
    parser.add_argument("--num_images", type=int, default=10,
                        help="Number of samples to visualize")
    parser.add_argument("--target_class", type=int, default=1,
                        help="Target class (0=No Tumor, 1=Has Tumor)")
    # Params frozen from optimization / pointing_game_sham.py
    parser.add_argument("--alpha", type=float, default=0.5,
                        help="SHAM blending weight (frozen: 0.5)")
    parser.add_argument("--gamma", type=float, default=0.9,
                        help="SHAM gamma exponent (frozen: 0.9)")
    parser.add_argument("--denoise_threshold", type=float, default=0.0,
                        help="SHAM denoise threshold — 0.0: no denoising (matches pointing_game_sham.py)")
    parser.add_argument("--iou_threshold", type=float, default=_IOU_THRESHOLD,
                        help="Binarize threshold for IoU titles")
    parser.add_argument("--num_background", type=int, default=8,
                        help="Background samples for SHAP (matches pointing_game_sham.py)")
    parser.add_argument("--device", type=str, default="cuda:1",
                        help="Compute device (e.g. cuda:0, cuda:1, cpu)")
    parser.add_argument("--seed", type=int, default=None,
                        help="Random seed. None = new samples each run")
    parser.add_argument("--output_dir", type=str, default=None)
    return parser.parse_args()


def main():
    args = parse_args()

    # Random seed
    seed = args.seed if args.seed is not None else random.randint(0, 99999)
    print(f"[INFO] Seed: {seed}")

    # Device
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"[INFO] Device: {device}")
    if device.type == "cuda":
        idx = device.index if device.index is not None else 0
        total = torch.cuda.get_device_properties(idx).total_memory / 1e9
        free  = (torch.cuda.get_device_properties(idx).total_memory
                 - torch.cuda.memory_allocated(idx)) / 1e9
        print(f"[INFO] GPU {idx}: {total:.1f} GB total, ~{free:.1f} GB free")

    # Configs
    dataset_config_path = str(PROJECT_ROOT / args.dataset_config)
    model_config_path   = str(PROJECT_ROOT / args.model_config)
    dataset_cfg = load_config(dataset_config_path)
    model_cfg   = load_config(model_config_path)

    use_channel = int(dataset_cfg.get("processing", {}).get("use_channel", 1))
    norm = dataset_cfg.get("normalization", {})
    mean_raw = norm.get("mean", [0.449])
    std_raw  = norm.get("std",  [0.226])
    mean = (mean_raw * 3) if len(mean_raw) == 1 else mean_raw
    std  = (std_raw  * 3) if len(std_raw)  == 1 else std_raw

    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])

    # Output directory
    output_dir_path = args.output_dir or f"results/brats2020/xai_visualizations_debug"
    output_dir = PROJECT_ROOT / output_dir_path
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] Output directory: {output_dir}")

    # Collect samples
    print(f"[INFO] Collecting samples for class {args.target_class}...")
    sample_paths = collect_brats_samples(
        dataset_config_path=dataset_config_path,
        split=args.split,
        num_images=args.num_images,
        target_class=args.target_class,
        seed=seed,
    )
    print(f"[INFO] Selected {len(sample_paths)} samples (split={args.split}, class={args.target_class})")

    # Load model
    weights_path = str(PROJECT_ROOT / model_cfg["weights"]["brats2020_best"])
    print(f"[INFO] Loading model from {weights_path}")
    model = load_model(
        model_name=model_cfg["model_name"],
        num_classes=dataset_cfg["num_classes"],
        weights_path=weights_path,
        device=str(device),
    )
    model.eval()
    target_layer = get_target_layer(model, model_cfg["model_name"])

    # Background for SHAP (num_background=8 matches pointing_game_sham.py)
    print(f"[INFO] Building SHAP background (n={args.num_background})...")
    bg_tensor = collect_brats_background(
        dataset_config_path=dataset_config_path,
        num_background=args.num_background,
        seed=seed,
        use_channel=use_channel,
        transform=transform,
    ).to(device)
    explainer = create_sham_explainer(model, bg_tensor, device)
    print("[INFO] SHAP explainer initialized")

    print(f"[INFO] SHAM alpha={args.alpha} gamma={args.gamma} denoise={args.denoise_threshold}")

    # Main loop
    for h5_path in tqdm(sample_paths, desc="Generating combined XAI"):
        img_id = Path(h5_path).stem                # e.g. volume_5_slice_72

        # Load image
        img_rgb = load_brats_image_rgb(h5_path, use_channel)         # (H,W,3) uint8
        img_tensor = transform(img_rgb).unsqueeze(0).to(device)      # (1,3,224,224)

        # Load mask
        mask_np = load_brats_binary_mask(h5_path, target_size=(224, 224))

        # Model prediction
        with torch.no_grad():
            logits = model(img_tensor)
            probs  = torch.softmax(logits, dim=1).cpu().numpy()[0]
        pred_class  = int(np.argmax(probs))
        pred_label  = CLASS_NAMES[pred_class]
        gt_label    = CLASS_NAMES[args.target_class]

        # Heatmaps
        heatmap_gc = calculate_gradcam(model, img_tensor, pred_class, target_layer, device)

        heatmap_shap, shap_ok = calculate_shap_with_cpu_fallback(
            explainer, img_tensor, pred_class, device
        )
        if not shap_ok:
            print(f"  [WARN] {img_id}: SHAP failed → SHAM uses GradCAM only (alpha=1.0)")

        effective_alpha = args.alpha if shap_ok else 1.0
        heatmap_sham = calculate_sham(
            heatmap_gc, heatmap_shap,
            alpha=effective_alpha,
            gamma=args.gamma,
            denoise_threshold=args.denoise_threshold,
        )

        # Denormalize original
        original_np = denormalize_image(img_tensor.cpu(), mean=mean, std=std)

        # Save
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

    print(f"\n[DONE] Saved {len(sample_paths)} combined images to: {output_dir}")


if __name__ == "__main__":
    main()
