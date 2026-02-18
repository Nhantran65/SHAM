#!/usr/bin/env python3
"""
SHAM Pointing Game evaluation for ISLES2022 stratified dataset.
"""

import argparse
import random
import sys
from pathlib import Path

import cv2
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

matplotlib.use("Agg")

sys.path.append(str(Path(__file__).resolve().parent.parent.parent.parent.parent))

from src.core.isles2022_loader import get_isles2022_stratified_dataloaders
from src.core.model import get_target_layer, load_model
from src.core.sham import calculate_raw_heatmaps, calculate_sham, create_sham_explainer
from src.utils.io_utils import create_output_directory, load_config
from src.utils.preprocessing import get_default_transforms


class GenericEvalDataset(Dataset):
    def __init__(self, image_paths, transforms):
        self.image_paths = image_paths
        self.transforms = transforms

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image = cv2.imread(self.image_paths[idx], cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Failed to load image: {self.image_paths[idx]}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return self.transforms(image), 0


def load_ground_truth_mask(mask_path: str) -> np.ndarray | None:
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return None
    if mask.shape != (224, 224):
        mask = cv2.resize(mask, (224, 224), interpolation=cv2.INTER_NEAREST)
    return (mask > 0).astype(np.uint8)


def collect_isles_positive_pairs(dataset_config_path: str, split: str, num_images: int, seed: int):
    _, val_loader, test_loader = get_isles2022_stratified_dataloaders(
        dataset_config_path=dataset_config_path,
        batch_size=1,
        num_workers=4,
    )
    dataset = {"val": val_loader.dataset, "test": test_loader.dataset}[split]
    df = dataset.df
    root = dataset.dataset_root

    pairs = []
    for _, row in df[df["label"] == 1].iterrows():
        img_path = root / row["image_path"]
        mask_path = root / row["mask_path"]
        if img_path.exists() and mask_path.exists():
            pairs.append((str(img_path), str(mask_path)))

    if len(pairs) < num_images:
        raise RuntimeError(
            f"Requested num_images={num_images}, but only {len(pairs)} positive samples are available in {split}."
        )

    rng = random.Random(seed)
    return rng.sample(pairs, num_images)


def collect_isles_train_background_images(dataset_config_path: str, num_background: int, seed: int) -> list[str]:
    """Collect SHAP background images from ISLES train split."""
    train_loader, _, _ = get_isles2022_stratified_dataloaders(
        dataset_config_path=dataset_config_path,
        batch_size=1,
        num_workers=4,
    )
    dataset = train_loader.dataset
    df = dataset.df
    root = dataset.dataset_root

    image_paths = []
    for _, row in df.iterrows():
        img_path = root / row["image_path"]
        if img_path.exists():
            image_paths.append(str(img_path))

    if len(image_paths) < num_background:
        raise RuntimeError(
            f"Requested num_background={num_background}, but only {len(image_paths)} train samples are available."
        )
    return random.Random(seed).sample(image_paths, num_background)


def compute_pointing_game_hit_rate(heatmap: np.ndarray, gt_mask: np.ndarray, tolerance_radius: int) -> int:
    max_y, max_x = np.unravel_index(np.argmax(heatmap), heatmap.shape)
    yy, xx = np.indices(heatmap.shape)
    radius_mask = ((yy - max_y) ** 2 + (xx - max_x) ** 2) <= (tolerance_radius ** 2)
    hit = np.logical_and(radius_mask, gt_mask > 0)
    return int(np.any(hit))


def plot_summary(results_summary: dict, output_path: Path, tolerance_radius: int):
    methods = ["Grad-CAM", "SHAP", "SHAM"]
    values = [
        results_summary["gradcam_mean"],
        results_summary["shap_mean"],
        results_summary["sham_mean"],
    ]
    errors = [
        results_summary["gradcam_std"],
        results_summary["shap_std"],
        results_summary["sham_std"],
    ]

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(methods, values, yerr=errors, capsize=10, alpha=0.85)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2.0, bar.get_height(), f"{val:.3f}", ha="center", va="bottom")

    ax.set_title(f"ISLES2022 Pointing Game (radius={tolerance_radius}px)")
    ax.set_ylabel("Hit Rate")
    ax.set_ylim(-0.1, 1.1)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="SHAM Pointing Game for ISLES2022")
    parser.add_argument("--dataset_config", type=str, default="configs/datasets/isles2022_stratified.yaml")
    parser.add_argument("--model_config", type=str, default="configs/model.yaml")
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"])
    parser.add_argument("--num_images", type=int, default=100)
    parser.add_argument("--num_samples", type=int, default=None, help="Alias for --num_images")
    parser.add_argument("--num_background", type=int, default=8, help="Number of images for SHAP background")
    parser.add_argument("--tolerance_radius", type=int, default=10)
    parser.add_argument("--alpha", type=float, default=0.6, help="Frozen default from optimization")
    parser.add_argument("--threshold", type=float, default=0.25, help="Frozen threshold metadata from optimization")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", type=str, default=None)
    args = parser.parse_args()

    effective_num = args.num_samples if args.num_samples is not None else args.num_images
    dataset_cfg = load_config(args.dataset_config)
    model_cfg = load_config(args.model_config)

    if dataset_cfg["name"] != "isles2022_stratified":
        raise ValueError(f"This script only supports isles2022_stratified, got {dataset_cfg['name']}")

    if args.output_dir is None:
        args.output_dir = f"results/{dataset_cfg['name']}/pointing_game"
    output_dir = Path(args.output_dir) / f"pointing_game_radius_{args.tolerance_radius}"
    create_output_directory(output_dir)

    pairs = collect_isles_positive_pairs(args.dataset_config, args.split, effective_num, args.seed)
    image_paths = [p[0] for p in pairs]
    mask_paths = [p[1] for p in pairs]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights_path = model_cfg["weights"].get("isles2022_stratified_best")
    model = load_model(
        model_name=model_cfg["model_name"],
        num_classes=dataset_cfg["num_classes"],
        weights_path=weights_path,
        device=str(device),
    )
    model.eval()
    target_layer = get_target_layer(model, model_cfg["model_name"])

    transforms = get_default_transforms(image_size=224)
    eval_ds = GenericEvalDataset(image_paths=image_paths, transforms=transforms)
    eval_loader = DataLoader(eval_ds, batch_size=1, shuffle=False)

    bg_paths = collect_isles_train_background_images(
        dataset_config_path=args.dataset_config,
        num_background=args.num_background,
        seed=args.seed,
    )
    bg_ds = GenericEvalDataset(image_paths=bg_paths, transforms=transforms)
    bg = torch.stack([bg_ds[i][0] for i in range(len(bg_ds))]).to(device)
    explainer = create_sham_explainer(model, bg, device)

    gc_hits, shap_hits, sham_hits = [], [], []
    per_image_rows = []

    for idx, (images, _) in enumerate(tqdm(eval_loader, desc="Pointing Game")):
        images = images.to(device)
        with torch.no_grad():
            outputs = model(images)
            pred_class = torch.argmax(torch.softmax(outputs, dim=1), dim=1).item()

        gt_mask = load_ground_truth_mask(mask_paths[idx])
        if gt_mask is None:
            continue

        heatmap_gc, heatmap_s = calculate_raw_heatmaps(model, explainer, images, pred_class, target_layer, device)
        heatmap_sham = calculate_sham(
            heatmap_gc,
            heatmap_s,
            alpha=args.alpha,
            gamma=0.9,
            denoise_threshold=0.0,
        )

        hit_gc = compute_pointing_game_hit_rate(heatmap_gc, gt_mask, args.tolerance_radius)
        hit_s = compute_pointing_game_hit_rate(heatmap_s, gt_mask, args.tolerance_radius)
        hit_sham = compute_pointing_game_hit_rate(heatmap_sham, gt_mask, args.tolerance_radius)

        gc_hits.append(hit_gc)
        shap_hits.append(hit_s)
        sham_hits.append(hit_sham)
        per_image_rows.append(
            {
                "image_id": Path(mask_paths[idx]).stem,
                "pred_class": pred_class,
                "hit_gradcam": hit_gc,
                "hit_shap": hit_s,
                "hit_sham": hit_sham,
            }
        )

    if not per_image_rows:
        raise RuntimeError("No valid samples were processed.")

    summary = {
        "dataset": dataset_cfg["name"],
        "split": args.split,
        "alpha": args.alpha,
        "threshold": args.threshold,
        "num_images": len(per_image_rows),
        "tolerance_radius": args.tolerance_radius,
        "gradcam_mean": float(np.mean(gc_hits)),
        "gradcam_std": float(np.std(gc_hits)),
        "shap_mean": float(np.mean(shap_hits)),
        "shap_std": float(np.std(shap_hits)),
        "sham_mean": float(np.mean(sham_hits)),
        "sham_std": float(np.std(sham_hits)),
    }

    pd.DataFrame(per_image_rows).to_csv(output_dir / "pointing_game_per_image.csv", index=False)
    pd.DataFrame(
        {
            "method": ["Grad-CAM", "SHAP", "SHAM"],
            "mean_hit_rate": [summary["gradcam_mean"], summary["shap_mean"], summary["sham_mean"]],
            "std_hit_rate": [summary["gradcam_std"], summary["shap_std"], summary["sham_std"]],
        }
    ).to_csv(output_dir / "pointing_game_results.csv", index=False)
    pd.Series(summary).to_json(output_dir / "summary.json", indent=2)
    plot_summary(summary, output_dir / "pointing_game_summary.png", args.tolerance_radius)

    print(f"[INFO] Saved outputs to: {output_dir}")


if __name__ == "__main__":
    main()
