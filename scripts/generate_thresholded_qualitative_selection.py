#!/usr/bin/env python3
"""Regenerate selected qualitative XAI rows using Figure-4-style thresholding."""

from __future__ import annotations

import csv
import random
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision.transforms as transforms
from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.core.model import get_target_layer, load_model
from src.core.sham import calculate_gradcam, calculate_sham, create_sham_explainer
from src.pipelines.metrics.brain_stroke.generate_xai_combined import (
    BINARY_NAMES as BRAIN_NAMES,
    calculate_shap_with_cpu_fallback as brain_shap,
    load_background_tensors as brain_background,
    load_brain_stroke_samples,
)
from src.pipelines.metrics.brats2020.generate_xai_combined import (
    CLASS_NAMES as BRATS_NAMES,
    calculate_shap_with_cpu_fallback as brats_shap,
    collect_brats_background,
    load_brats_binary_mask,
    load_brats_image_rgb,
)
from src.pipelines.metrics.brisc2025.generate_xai_combined import (
    CLASS_NAMES as BRISC_NAMES,
    calculate_shap_with_cpu_fallback as brisc_shap,
    collect_brisc_train_background,
)
from src.pipelines.metrics.isles2022.generate_xai_combined import (
    CLASS_NAMES as ISLES_NAMES,
    calculate_shap_with_cpu_fallback as isles_shap,
    collect_isles_background,
)
from src.utils.io_utils import load_config
from src.utils.visualization import create_heatmap_overlay, denormalize_image


@dataclass(frozen=True)
class RowSpec:
    row_label: str
    dataset: str
    class_name: str
    image_id: str
    target_class: int
    seed: int
    alpha: float
    tau: float


ROWS = [
    RowSpec("Brain Stroke\nNORMAL", "brain_stroke", "normal", "13597", 0, 9100, 0.5, 0.5),
    RowSpec("Brain Stroke\nSTROKE", "brain_stroke", "stroke", "12918", 1, 9101, 0.5, 0.5),
    RowSpec("BraTS2020\nPOSITIVE\n(lesion)", "brats2020", "has_tumor", "volume_327_slice_94", 1, 9211, 0.6, 0.5),
    RowSpec("BraTS2020\nNEGATIVE\n(no lesion)", "brats2020", "no_tumor", "volume_28_slice_81", 0, 9200, 0.6, 0.5),
    RowSpec("BRISC2025\nGLIOMA", "brisc2025", "glioma", "brisc2025_test_00022_gl_ax_t1", 0, 9310, 0.7, 0.5),
    RowSpec("BRISC2025\nMENINGIOMA", "brisc2025", "meningioma", "brisc2025_test_00555_me_sa_t1", 1, 9301, 0.7, 0.5),
    RowSpec("BRISC2025\nPITUITARY", "brisc2025", "pituitary", "brisc2025_test_00949_pi_sa_t1", 2, 9527, 0.7, 0.5),
    RowSpec("BRISC2025\nNO TUMOR", "brisc2025", "no_tumor", "brisc2025_test_00678_no_sa_t1", 3, 9303, 0.7, 0.5),
    RowSpec("ISLES2022\nPOSITIVE\n(lesion)", "isles2022", "lesion", "sub-strokecase0201_slice034", 1, 9527, 0.6, 0.4),
    RowSpec("ISLES2022\nNEGATIVE\n(no lesion)", "isles2022", "negative", "sub-strokecase0202_slice019", 0, 9400, 0.6, 0.4),
]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def normalize_heatmap(heatmap: np.ndarray) -> np.ndarray:
    h_min, h_max = float(heatmap.min()), float(heatmap.max())
    if h_max - h_min < 1e-6:
        return np.zeros_like(heatmap, dtype=np.float32)
    return ((heatmap - h_min) / (h_max - h_min)).astype(np.float32)


def compute_iou(heatmap: np.ndarray, mask_np: np.ndarray | None, tau: float) -> float:
    if mask_np is None or mask_np.sum() == 0:
        return float("nan")
    pred = normalize_heatmap(heatmap) >= tau
    gt = mask_np > 0
    inter = np.logical_and(pred, gt).sum()
    union = np.logical_or(pred, gt).sum()
    return float(inter / union) if union > 0 else 0.0


def fmt_iou(value: float) -> str:
    return "IoU=N/A" if np.isnan(value) else f"IoU={value:.3f}"


def mask_overlay(original_np: np.ndarray, mask_np: np.ndarray | None) -> np.ndarray:
    original_u8 = (np.clip(original_np, 0, 1) * 255).astype(np.uint8)
    if mask_np is None or mask_np.sum() == 0:
        return original_u8
    red = np.zeros_like(original_np, dtype=np.float32)
    red[:, :, 0] = mask_np
    return (np.clip(0.55 * original_np + 0.45 * red, 0, 1) * 255).astype(np.uint8)


def figure4_style_threshold_overlay(
    original_np: np.ndarray,
    heatmap: np.ndarray,
    tau: float,
    colormap: int,
    active_alpha: float,
    inactive_alpha: float = 0.42,
) -> np.ndarray:
    h_norm = normalize_heatmap(heatmap)
    active = h_norm >= tau

    image = np.clip(original_np, 0, 1)
    full_overlay = create_heatmap_overlay(image, h_norm, colormap=colormap, alpha=active_alpha)

    blue = np.zeros_like(image, dtype=np.float32)
    blue[:, :, 2] = 0.34
    inactive_bg = ((1 - inactive_alpha) * image + inactive_alpha * blue)
    inactive_bg = (np.clip(inactive_bg, 0, 1) * 255).astype(np.uint8)

    out = inactive_bg.copy()
    out[active] = full_overlay[active]
    return out


class ModelCache:
    def __init__(self, device: torch.device):
        self.device = device
        self.model_cfg = load_config(str(PROJECT_ROOT / "configs/model.yaml"))
        self._models: dict[str, tuple[torch.nn.Module, object]] = {}

    def get(self, dataset: str, num_classes: int, weight_key: str):
        if dataset in self._models:
            return self._models[dataset]
        weights_path = PROJECT_ROOT / self.model_cfg["weights"][weight_key]
        model = load_model(
            model_name=self.model_cfg["model_name"],
            num_classes=num_classes,
            weights_path=str(weights_path),
            device=str(self.device),
        )
        model.eval()
        target_layer = get_target_layer(model, self.model_cfg["model_name"])
        self._models[dataset] = (model, target_layer)
        return model, target_layer


def make_transform(mean, std):
    return transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])


def brain_row(row: RowSpec, cache: ModelCache):
    cfg = load_config(str(PROJECT_ROOT / "configs/datasets/brain_stroke.yaml"))
    transform = make_transform(cfg["normalization"]["mean"], cfg["normalization"]["std"])
    samples = load_brain_stroke_samples(PROJECT_ROOT, 5, row.target_class, row.seed)
    sample = next((s for s in samples if s["image_id"] == row.image_id), None)
    if sample is None:
        raise RuntimeError(f"Missing brain_stroke sample {row.image_id}")

    img = cv2.imread(str(sample["image_path"]), cv2.IMREAD_GRAYSCALE)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    img_tensor = transform(img_rgb).unsqueeze(0).to(cache.device)

    mask_np = None
    if sample["mask_path"] is not None:
        mask_raw = cv2.imread(str(sample["mask_path"]), cv2.IMREAD_GRAYSCALE)
        if mask_raw is not None:
            mask_np = (cv2.resize(mask_raw, (224, 224), interpolation=cv2.INTER_NEAREST) > 0).astype(np.float32)

    model, target_layer = cache.get("brain_stroke", cfg["num_classes"], "brain_stroke_best")
    bg = brain_background(samples, transform, cache.device, n_bg=10, seed=row.seed)
    explainer = create_sham_explainer(model, bg, cache.device)
    return model, target_layer, explainer, img_tensor, mask_np, BRAIN_NAMES[row.target_class], brain_shap


def brats_row(row: RowSpec, cache: ModelCache):
    cfg_path = PROJECT_ROOT / "configs/datasets/brats2020.yaml"
    cfg = load_config(str(cfg_path))
    use_channel = int(cfg.get("processing", {}).get("use_channel", 1))
    mean_raw = cfg["normalization"]["mean"]
    std_raw = cfg["normalization"]["std"]
    mean = mean_raw * 3 if len(mean_raw) == 1 else mean_raw
    std = std_raw * 3 if len(std_raw) == 1 else std_raw
    transform = make_transform(mean, std)

    h5_path = PROJECT_ROOT / cfg["data_root"] / cfg["hdf5_path"] / f"{row.image_id}.h5"
    img_rgb = load_brats_image_rgb(str(h5_path), use_channel)
    img_tensor = transform(img_rgb).unsqueeze(0).to(cache.device)
    mask_np = load_brats_binary_mask(str(h5_path), target_size=(224, 224))

    model, target_layer = cache.get("brats2020", cfg["num_classes"], "brats2020_best")
    bg = collect_brats_background(str(cfg_path), 8, row.seed, use_channel, transform).to(cache.device)
    explainer = create_sham_explainer(model, bg, cache.device)
    return model, target_layer, explainer, img_tensor, mask_np, BRATS_NAMES[row.target_class], brats_shap


def brisc_row(row: RowSpec, cache: ModelCache):
    cfg = load_config(str(PROJECT_ROOT / "configs/datasets/brisc2025.yaml"))
    mean = cfg["normalization"]["mean"]
    std = cfg["normalization"]["std"]
    transform = make_transform(mean, std)

    if row.target_class == 3:
        img_path = PROJECT_ROOT / cfg["classification_path"] / "test" / "no_tumor" / f"{row.image_id}.jpg"
        mask_np = np.zeros((224, 224), dtype=np.float32)
    else:
        img_path = PROJECT_ROOT / cfg["segmentation_path"] / "test" / "images" / f"{row.image_id}.jpg"
        mask_path = PROJECT_ROOT / cfg["segmentation_path"] / "test" / "masks" / f"{row.image_id}.png"
        mask_raw = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        mask_np = (cv2.resize(mask_raw, (224, 224), interpolation=cv2.INTER_NEAREST) > 0).astype(np.float32)

    img_bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_tensor = transform(img_rgb).unsqueeze(0).to(cache.device)

    model, target_layer = cache.get("brisc2025", cfg["num_classes"], "brisc2025_best")
    bg = collect_brisc_train_background(cfg, 8, row.seed, transform).to(cache.device)
    explainer = create_sham_explainer(model, bg, cache.device)
    return model, target_layer, explainer, img_tensor, mask_np, BRISC_NAMES[row.target_class], brisc_shap


def isles_row(row: RowSpec, cache: ModelCache):
    cfg_path = PROJECT_ROOT / "configs/datasets/isles2022_stratified.yaml"
    cfg = load_config(str(cfg_path))
    mean = cfg["normalization"]["mean"]
    std = cfg["normalization"]["std"]
    transform = make_transform(mean, std)

    split = "positive" if row.target_class == 1 else "negative"
    img_path = PROJECT_ROOT / cfg["dataset_path"] / "test" / split / f"{row.image_id}.png"
    mask_path = PROJECT_ROOT / cfg["dataset_path"] / "test" / split / f"{row.image_id}_mask.png"
    img_bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_tensor = transform(img_rgb).unsqueeze(0).to(cache.device)
    mask_raw = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    mask_np = (cv2.resize(mask_raw, (224, 224), interpolation=cv2.INTER_NEAREST) > 0).astype(np.float32)

    model, target_layer = cache.get("isles2022", cfg["num_classes"], "isles2022_stratified_best")
    bg = collect_isles_background(str(cfg_path), 8, row.seed, transform).to(cache.device)
    explainer = create_sham_explainer(model, bg, cache.device)
    return model, target_layer, explainer, img_tensor, mask_np, ISLES_NAMES[row.target_class], isles_shap


def render_row(row: RowSpec, cache: ModelCache, out_dir: Path) -> tuple[Path, dict[str, str]]:
    set_seed(row.seed)
    builders = {
        "brain_stroke": brain_row,
        "brats2020": brats_row,
        "brisc2025": brisc_row,
        "isles2022": isles_row,
    }
    model, target_layer, explainer, img_tensor, mask_np, gt_label, shap_fn = builders[row.dataset](row, cache)

    with torch.no_grad():
        pred_class = int(torch.argmax(model(img_tensor), dim=1).item())

    heatmap_gc = calculate_gradcam(model, img_tensor, pred_class, target_layer, cache.device)
    heatmap_shap, shap_ok = shap_fn(explainer, img_tensor, pred_class, cache.device)
    heatmap_sham = calculate_sham(
        heatmap_gc,
        heatmap_shap,
        alpha=row.alpha if shap_ok else 1.0,
        gamma=0.9,
        denoise_threshold=0.0,
    )

    original_np = denormalize_image(img_tensor.cpu())
    iou_gc = compute_iou(heatmap_gc, mask_np, row.tau)
    iou_shap = compute_iou(np.maximum(heatmap_shap, 0), mask_np, row.tau)
    iou_sham = compute_iou(heatmap_sham, mask_np, row.tau)

    panels = [
        (original_np * 255).astype(np.uint8),
        mask_overlay(original_np, mask_np),
        figure4_style_threshold_overlay(original_np, heatmap_gc, row.tau, cv2.COLORMAP_JET, active_alpha=0.45),
        figure4_style_threshold_overlay(
            original_np,
            np.maximum(heatmap_shap, 0),
            row.tau,
            cv2.COLORMAP_TURBO,
            active_alpha=0.50,
        ),
        figure4_style_threshold_overlay(original_np, heatmap_sham, row.tau, cv2.COLORMAP_JET, active_alpha=0.45),
    ]
    titles = [
        f"Original\n[{gt_label}]",
        "GT Mask",
        f"Grad-CAM\n{fmt_iou(iou_gc)}",
        f"SHAP\n{fmt_iou(iou_shap)}",
        f"SHAM\n{fmt_iou(iou_sham)}",
    ]

    fig, axes = plt.subplots(1, 5, figsize=(22, 4.8), facecolor="white")
    for ax, panel, title in zip(axes, panels, titles):
        ax.imshow(panel)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.axis("off")
    plt.tight_layout()

    safe_name = f"{row.dataset}_{row.class_name}_{row.image_id}_thresholded_figure4_style.png"
    out_path = out_dir / safe_name
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    info = {
        "row_label": row.row_label.replace("\n", " / "),
        "dataset": row.dataset,
        "class_name": row.class_name,
        "image_id": row.image_id,
        "alpha": f"{row.alpha:.2f}",
        "tau": f"{row.tau:.2f}",
        "pred_class": str(pred_class),
        "iou_gradcam": "" if np.isnan(iou_gc) else f"{iou_gc:.6f}",
        "iou_shap": "" if np.isnan(iou_shap) else f"{iou_shap:.6f}",
        "iou_sham": "" if np.isnan(iou_sham) else f"{iou_sham:.6f}",
        "output_path": str(out_path),
    }
    return out_path, info


def build_composite(row_paths: list[tuple[RowSpec, Path]], out_path: Path) -> None:
    try:
        title_font = ImageFont.truetype("DejaVuSans.ttf", 40)
        label_font = ImageFont.truetype("DejaVuSans.ttf", 28)
        small_font = ImageFont.truetype("DejaVuSans.ttf", 22)
    except Exception:
        title_font = label_font = small_font = ImageFont.load_default()

    strip_w = 2300
    label_w = 360
    pad_x = 24
    row_gap = 8
    title_h = 92
    header_h = 54
    line = (34, 113, 139)

    resized = []
    for row, path in row_paths:
        im = Image.open(path).convert("RGB")
        h = int(im.height * strip_w / im.width)
        resized.append((row.row_label, im.resize((strip_w, h), Image.Resampling.LANCZOS)))

    row_h = max(im.height for _, im in resized)
    width = label_w + strip_w + pad_x * 2
    height = title_h + header_h + len(resized) * row_h + (len(resized) + 1) * row_gap
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)

    title = "SHAM for Reliable Lesion Localization"
    title_bbox = draw.textbbox((0, 0), title, font=title_font)
    draw.text(((width - (title_bbox[2] - title_bbox[0])) // 2, 24), title, fill=(0, 0, 0), font=title_font)

    y = title_h
    draw.rectangle([pad_x, y, width - pad_x, y + header_h], outline=line, width=2)
    draw.text((pad_x + 92, y + 12), "Classes", fill=(0, 0, 0), font=small_font)
    draw.text((label_w + pad_x + 740, y + 12), "Original | Ground-truth Mask | Grad-CAM | SHAP | SHAM", fill=(0, 0, 0), font=small_font)
    y += header_h + row_gap

    for label, im in resized:
        row_top = y
        draw.rectangle([pad_x, row_top, width - pad_x, row_top + row_h], outline=line, width=2)
        draw.line([label_w + pad_x, row_top, label_w + pad_x, row_top + row_h], fill=line, width=2)
        lines = label.split("\n")
        text_heights = [draw.textbbox((0, 0), text, font=label_font)[3] for text in lines]
        text_total = sum(text_heights) + (len(lines) - 1) * 8
        ty = row_top + (row_h - text_total) // 2
        for text in lines:
            bbox = draw.textbbox((0, 0), text, font=label_font)
            tx = pad_x + (label_w - (bbox[2] - bbox[0])) // 2
            draw.text((tx, ty), text, fill=(0, 0, 0), font=label_font)
            ty += (bbox[3] - bbox[1]) + 8
        canvas.paste(im, (label_w + pad_x, row_top + (row_h - im.height) // 2))
        y += row_h + row_gap

    canvas.save(out_path)


def main() -> None:
    device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")
    root = PROJECT_ROOT / "results/qualitative_xai_selection_20260709"
    out_dir = root / "thresholded_figure4_style"
    out_dir.mkdir(parents=True, exist_ok=True)

    cache = ModelCache(device)
    row_paths: list[tuple[RowSpec, Path]] = []
    infos: list[dict[str, str]] = []
    for index, row in enumerate(ROWS, start=1):
        print(f"[{index}/{len(ROWS)}] {row.dataset} / {row.class_name} / {row.image_id}")
        path, info = render_row(row, cache, out_dir)
        row_paths.append((row, path))
        infos.append(info)

    manifest = out_dir / "thresholded_figure4_style_manifest.csv"
    with manifest.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(infos[0].keys()))
        writer.writeheader()
        writer.writerows(infos)

    composite_path = out_dir / "qualitative_xai_selected_grid_thresholded_figure4_style.png"
    build_composite(row_paths, composite_path)

    readme = out_dir / "README.md"
    readme.write_text(
        "# Thresholded Figure-4-Style Qualitative XAI\n\n"
        "This folder contains regenerated qualitative images. The original Figure-4 overlay style is preserved, "
        "but heatmap evidence below the IoU threshold is muted instead of shown as active color.\n\n"
        "- Per-row PNGs: `*_thresholded_figure4_style.png`\n"
        "- Composite grid: `qualitative_xai_selected_grid_thresholded_figure4_style.png`\n"
        "- Manifest: `thresholded_figure4_style_manifest.csv`\n"
    )

    print(f"[DONE] Rows: {out_dir}")
    print(f"[DONE] Composite: {composite_path}")
    print(f"[DONE] Manifest: {manifest}")


if __name__ == "__main__":
    main()
