#!/usr/bin/env python3
"""
SHAM Pointing Game evaluation for BraTS2020.
"""

import argparse
import random
import sys
from pathlib import Path

import cv2
import h5py
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

matplotlib.use("Agg")

sys.path.append(str(Path(__file__).resolve().parent.parent.parent.parent.parent))

from src.core.brats2020_loader import get_brats2020_dataloaders
from src.core.model import get_target_layer, load_model
from src.core.sham import calculate_raw_heatmaps, calculate_sham, create_sham_explainer
from src.utils.io_utils import create_output_directory, load_config
from src.utils.preprocessing import get_default_transforms


def _normalize_to_uint8(image_2d: np.ndarray) -> np.ndarray:
    image_2d = image_2d.astype(np.float32)
    min_val = float(image_2d.min())
    max_val = float(image_2d.max())
    if max_val > min_val:
        image_2d = (image_2d - min_val) / (max_val - min_val)
    else:
        image_2d = np.zeros_like(image_2d, dtype=np.float32)
    return (image_2d * 255.0).clip(0, 255).astype(np.uint8)


def load_brats_image_rgb(h5_path: str, use_channel: int) -> np.ndarray:
    with h5py.File(h5_path, "r") as f:
        image_4ch = f["image"][:]
    if image_4ch.ndim != 3 or use_channel >= image_4ch.shape[2]:
        raise ValueError(f"Invalid image shape {image_4ch.shape} or channel index {use_channel}: {h5_path}")
    gray = _normalize_to_uint8(image_4ch[:, :, use_channel])
    return np.stack([gray, gray, gray], axis=-1)


def load_brats_binary_mask(h5_path: str, target_size: tuple[int, int] = (224, 224)) -> np.ndarray | None:
    try:
        with h5py.File(h5_path, "r") as f:
            mask_3ch = f["mask"][:]  # (H, W, 3)
        if mask_3ch.ndim != 3:
            return None
        binary_mask = (mask_3ch.sum(axis=2) > 0).astype(np.uint8)
        if binary_mask.shape != target_size:
            binary_mask = cv2.resize(binary_mask, (target_size[1], target_size[0]), interpolation=cv2.INTER_NEAREST)
        return (binary_mask > 0).astype(np.uint8)
    except Exception:
        return None


class GenericEvalDataset(Dataset):
    def __init__(self, image_paths: list[str], transforms, use_channel: int):
        self.image_paths = image_paths
        self.transforms = transforms
        self.use_channel = use_channel

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image = load_brats_image_rgb(self.image_paths[idx], self.use_channel)
        return self.transforms(image), 0


def collect_brats_positive_pairs(dataset_config_path: str, split: str, num_images: int, seed: int) -> list[tuple[str, str]]:
    _, val_loader, test_loader = get_brats2020_dataloaders(
        dataset_config_path=dataset_config_path,
        batch_size=1,
        num_workers=4,
    )
    dataset = {"val": val_loader.dataset, "test": test_loader.dataset}[split]
    df = dataset.df
    hdf5_dir = dataset.hdf5_dir

    pos_df = df[df["target"] == 1].copy()
    lesion_cols = {"label0_pxl_cnt", "label1_pxl_cnt", "label2_pxl_cnt"}
    if lesion_cols.issubset(set(pos_df.columns)):
        pos_df["tumor_pixels"] = pos_df["label0_pxl_cnt"] + pos_df["label1_pxl_cnt"] + pos_df["label2_pxl_cnt"]
        pos_df = pos_df[pos_df["tumor_pixels"] > 0]

    pairs = []
    for _, row in pos_df.iterrows():
        h5_path = hdf5_dir / f"volume_{int(row['volume'])}_slice_{int(row['slice'])}.h5"
        if h5_path.exists():
            pairs.append((str(h5_path), str(h5_path)))

    if len(pairs) < num_images:
        raise RuntimeError(
            f"Requested num_images={num_images}, but only {len(pairs)} positive BraTS samples are available in {split}."
        )
    return random.Random(seed).sample(pairs, num_images)


def collect_brats_train_background_images(dataset_config_path: str, num_background: int, seed: int) -> list[str]:
    train_loader, _, _ = get_brats2020_dataloaders(
        dataset_config_path=dataset_config_path,
        batch_size=1,
        num_workers=4,
    )
    dataset = train_loader.dataset
    df = dataset.df
    hdf5_dir = dataset.hdf5_dir

    image_paths = []
    for _, row in df.iterrows():
        h5_path = hdf5_dir / f"volume_{int(row['volume'])}_slice_{int(row['slice'])}.h5"
        if h5_path.exists():
            image_paths.append(str(h5_path))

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

    ax.set_title(f"BraTS2020 Pointing Game (radius={tolerance_radius}px)")
    ax.set_ylabel("Hit Rate")
    ax.set_ylim(-0.1, 1.1)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def write_detailed_summary(
    per_image_df: pd.DataFrame,
    output_dir: Path,
    dataset_name: str,
    split: str,
    alpha: float,
    threshold: float,
    gamma: float,
    tolerance_radius: int,
):
    summary_lines = []
    summary_lines.append("=" * 96)
    summary_lines.append("BraTS2020 Pointing Game Summary")
    summary_lines.append("=" * 96)
    summary_lines.append(f"Dataset          : {dataset_name}")
    summary_lines.append(f"Split            : {split}")
    summary_lines.append(f"Alpha            : {alpha}")
    summary_lines.append(f"Threshold        : {threshold}")
    summary_lines.append(f"Gamma            : {gamma}")
    summary_lines.append(f"Tolerance radius : {tolerance_radius}")
    summary_lines.append(f"Num images       : {len(per_image_df)}")
    summary_lines.append("-" * 96)

    method_cols = {
        "gradcam": "hit_gradcam",
        "shap": "hit_shap",
        "sham": "hit_sham",
    }
    for method in ["gradcam", "shap", "sham"]:
        vals = per_image_df[method_cols[method]].astype(float)
        summary_lines.append(
            f"{method.upper():<8} | HitRate={vals.mean():.4f} +- {vals.std():.4f}"
        )

    summary_lines.append("-" * 96)
    summary_lines.append("By predicted class")
    for pred_class in sorted(per_image_df["pred_class"].unique()):
        sub = per_image_df[per_image_df["pred_class"] == pred_class]
        summary_lines.append(f"  pred_class={pred_class} (n={len(sub)})")
        for method in ["gradcam", "shap", "sham"]:
            vals = sub[method_cols[method]].astype(float)
            summary_lines.append(f"    {method.upper():<8} | HitRate={vals.mean():.4f}")

    summary_lines.append("=" * 96)
    summary_text = "\n".join(summary_lines)
    with open(output_dir / "pointing_game_final_summary.txt", "w") as f:
        f.write(summary_text)


def main():
    parser = argparse.ArgumentParser(description="SHAM Pointing Game for BraTS2020")
    parser.add_argument("--dataset_config", type=str, default="configs/datasets/brats2020.yaml")
    parser.add_argument("--model_config", type=str, default="configs/model.yaml")
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"])
    parser.add_argument("--num_images", type=int, default=100)
    parser.add_argument("--num_samples", type=int, default=None, help="Alias for --num_images")
    parser.add_argument("--num_background", type=int, default=8, help="Number of train images for SHAP background")
    parser.add_argument("--tolerance_radius", type=int, default=10)
    parser.add_argument("--alpha", type=float, default=0.5, help="Frozen default from optimization")
    parser.add_argument("--threshold", type=float, default=0.4, help="Frozen threshold metadata from optimization")
    parser.add_argument("--gamma", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", type=str, default=None)
    args = parser.parse_args()

    effective_num = args.num_samples if args.num_samples is not None else args.num_images
    dataset_cfg = load_config(args.dataset_config)
    model_cfg = load_config(args.model_config)

    if dataset_cfg["name"] != "brats2020":
        raise ValueError(f"This script only supports brats2020, got {dataset_cfg['name']}")

    if args.output_dir is None:
        args.output_dir = f"results/{dataset_cfg['name']}/pointing_game"
    output_dir = Path(args.output_dir) / f"pointing_game_radius_{args.tolerance_radius}"
    create_output_directory(output_dir)

    pairs = collect_brats_positive_pairs(args.dataset_config, args.split, effective_num, args.seed)
    image_paths = [p[0] for p in pairs]
    mask_paths = [p[1] for p in pairs]

    use_channel = int(dataset_cfg.get("processing", {}).get("use_channel", 1))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(
        model_name=model_cfg["model_name"],
        num_classes=dataset_cfg["num_classes"],
        weights_path=model_cfg["weights"]["brats2020_best"],
        device=str(device),
    )
    model.eval()
    target_layer = get_target_layer(model, model_cfg["model_name"])

    transforms = get_default_transforms(image_size=224)
    eval_ds = GenericEvalDataset(image_paths=image_paths, transforms=transforms, use_channel=use_channel)
    eval_loader = DataLoader(eval_ds, batch_size=1, shuffle=False)

    bg_paths = collect_brats_train_background_images(
        dataset_config_path=args.dataset_config,
        num_background=args.num_background,
        seed=args.seed,
    )
    bg_ds = GenericEvalDataset(image_paths=bg_paths, transforms=transforms, use_channel=use_channel)
    bg = torch.stack([bg_ds[i][0] for i in range(len(bg_ds))]).to(device)
    explainer = create_sham_explainer(model, bg, device)

    gc_hits, shap_hits, sham_hits = [], [], []
    per_image_rows = []

    for idx, (images, _) in enumerate(tqdm(eval_loader, desc="Pointing Game")):
        images = images.to(device)
        with torch.no_grad():
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            pred_class = torch.argmax(probs, dim=1).item()
            pred_prob = probs[0, pred_class].item()
            pred_logit = outputs[0, pred_class].item()

        gt_mask = load_brats_binary_mask(mask_paths[idx], target_size=(224, 224))
        if gt_mask is None:
            continue

        heatmap_gc, heatmap_s = calculate_raw_heatmaps(model, explainer, images, pred_class, target_layer, device)
        heatmap_sham = calculate_sham(
            heatmap_gc,
            heatmap_s,
            alpha=args.alpha,
            gamma=args.gamma,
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
                "pred_prob": pred_prob,
                "pred_logit": pred_logit,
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
        "gamma": args.gamma,
        "num_images": len(per_image_rows),
        "num_background": args.num_background,
        "tolerance_radius": args.tolerance_radius,
        "gradcam_mean": float(np.mean(gc_hits)),
        "gradcam_std": float(np.std(gc_hits)),
        "shap_mean": float(np.mean(shap_hits)),
        "shap_std": float(np.std(shap_hits)),
        "sham_mean": float(np.mean(sham_hits)),
        "sham_std": float(np.std(sham_hits)),
    }

    per_image_df = pd.DataFrame(per_image_rows)
    per_image_df.to_csv(output_dir / "pointing_game_per_image.csv", index=False)
    summary_by_pred = (
        per_image_df.groupby("pred_class")[["hit_gradcam", "hit_shap", "hit_sham"]].agg(["mean", "std"])
    )
    summary_by_pred.to_csv(output_dir / "summary_by_pred_class.csv")
    pd.DataFrame(
        {
            "method": ["Grad-CAM", "SHAP", "SHAM"],
            "mean_hit_rate": [summary["gradcam_mean"], summary["shap_mean"], summary["sham_mean"]],
            "std_hit_rate": [summary["gradcam_std"], summary["shap_std"], summary["sham_std"]],
        }
    ).to_csv(output_dir / "pointing_game_results.csv", index=False)
    pd.Series(summary).to_json(output_dir / "summary.json", indent=2)
    write_detailed_summary(
        per_image_df=per_image_df,
        output_dir=output_dir,
        dataset_name=dataset_cfg["name"],
        split=args.split,
        alpha=args.alpha,
        threshold=args.threshold,
        gamma=args.gamma,
        tolerance_radius=args.tolerance_radius,
    )
    plot_summary(summary, output_dir / "pointing_game_summary.png", args.tolerance_radius)

    print(f"[INFO] Saved outputs to: {output_dir}")


if __name__ == "__main__":
    main()

