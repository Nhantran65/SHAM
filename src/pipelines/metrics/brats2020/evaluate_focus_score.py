#!/usr/bin/env python3
"""
SHAM Focus Score evaluation for BraTS2020.

Mosaic layout:
    [Target] [Non-Target]
    [Non-Target] [Target]
"""

import argparse
import random
import sys
from pathlib import Path

import cv2
import h5py
import matplotlib
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torchvision.transforms as transforms
from PIL import Image
from tqdm import tqdm

matplotlib.use("Agg")

sys.path.append(str(Path(__file__).resolve().parent.parent.parent.parent.parent))

from src.core.brats2020_loader import get_brats2020_dataloaders
from src.core.model import get_target_layer, load_model
from src.core.sham import calculate_raw_heatmaps, calculate_sham, create_sham_explainer, normalize_heatmap
from src.utils.io_utils import load_config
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


def load_brats_images(dataset_config_path: str, split: str):
    _, val_loader, test_loader = get_brats2020_dataloaders(
        dataset_config_path=dataset_config_path,
        batch_size=1,
        num_workers=4,
    )
    dataset = {"val": val_loader.dataset, "test": test_loader.dataset}[split]
    df = dataset.df
    hdf5_dir = dataset.hdf5_dir

    image_dict = {0: [], 1: []}
    for _, row in df.iterrows():
        h5_path = hdf5_dir / f"volume_{int(row['volume'])}_slice_{int(row['slice'])}.h5"
        if h5_path.exists():
            image_dict[int(row["target"])].append(str(h5_path))

    return image_dict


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


def load_and_prepare_image(image_path: str, transform, device, use_channel: int):
    image = load_brats_image_rgb(image_path, use_channel)
    image = cv2.resize(image, (224, 224))
    image_np = image.copy()
    image_tensor = transform(image).unsqueeze(0).to(device)
    return image_np, image_tensor


def create_mosaic(image_paths, transform, device, use_channel):
    tiles = []
    for path in image_paths:
        image_np, _ = load_and_prepare_image(path, transform, device, use_channel)
        tiles.append(image_np)

    top = np.concatenate((tiles[0], tiles[1]), axis=1)
    bottom = np.concatenate((tiles[2], tiles[3]), axis=1)
    mosaic = np.concatenate((top, bottom), axis=0)
    return mosaic


def prepare_mosaic_tensor(mosaic_np, device):
    transform_norm = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    mosaic_pil = Image.fromarray(mosaic_np).resize((224, 224), Image.BILINEAR)
    mosaic_tensor = transform_norm(mosaic_pil).unsqueeze(0).to(device)
    return mosaic_tensor


def compute_focus_values(heatmap: np.ndarray):
    h, w = heatmap.shape
    mid_h, mid_w = h // 2, w // 2
    return [
        float(np.sum(heatmap[:mid_h, :mid_w])),
        float(np.sum(heatmap[:mid_h, mid_w:])),
        float(np.sum(heatmap[mid_h:, :mid_w])),
        float(np.sum(heatmap[mid_h:, mid_w:])),
    ]


def calculate_focus_score(fi_values):
    target_act = fi_values[0] + fi_values[3]
    total_act = sum(fi_values)
    return target_act / total_act if total_act > 0 else 0.0


def visualize_focus_score_flow(mosaic_img, full_heatmap, fi_values, focus_score, class_labels_layout, output_path):
    fig = plt.figure(figsize=(18, 5), dpi=300)
    gs = fig.add_gridspec(1, 5, width_ratios=[1, 0.15, 1, 0.15, 1.4], wspace=0.05)

    ax1 = fig.add_subplot(gs[0])
    ax1.imshow(mosaic_img)
    ax1.axis("off")
    ax1.text(112, -20, class_labels_layout[0], fontsize=13, ha="center", va="bottom", color="#333333")
    ax1.text(336, -20, class_labels_layout[1], fontsize=13, ha="center", va="bottom", color="#333333")
    ax1.text(112, 468, class_labels_layout[2], fontsize=13, ha="center", va="top", color="#333333")
    ax1.text(336, 468, class_labels_layout[3], fontsize=13, ha="center", va="top", color="#333333")

    ax_arr1 = fig.add_subplot(gs[1])
    ax_arr1.axis("off")
    arrow1 = patches.FancyArrowPatch(
        (0.1, 0.5),
        (0.9, 0.5),
        transform=ax_arr1.transAxes,
        arrowstyle="simple,head_length=0.7,head_width=0.8,tail_width=0.3",
        facecolor="white",
        edgecolor="#2F4F4F",
        linewidth=1.5,
        mutation_scale=40,
    )
    ax_arr1.add_patch(arrow1)

    ax2 = fig.add_subplot(gs[2])
    ax2.imshow(full_heatmap, cmap="viridis")
    ax2.axis("off")
    ax2.text(20, 10, f"{fi_values[0]:.2f}", fontsize=13, ha="left", va="top")
    ax2.text(204, 10, f"{fi_values[1]:.2f}", fontsize=13, ha="right", va="top")
    ax2.text(20, 214, f"{fi_values[2]:.2f}", fontsize=13, ha="left", va="bottom")
    ax2.text(204, 214, f"{fi_values[3]:.2f}", fontsize=13, ha="right", va="bottom")

    ax_arr2 = fig.add_subplot(gs[3])
    ax_arr2.axis("off")
    arrow2 = patches.FancyArrowPatch(
        (0.1, 0.5),
        (0.9, 0.5),
        transform=ax_arr2.transAxes,
        arrowstyle="simple,head_length=0.7,head_width=0.8,tail_width=0.3",
        facecolor="white",
        edgecolor="#2F4F4F",
        linewidth=1.5,
        mutation_scale=40,
    )
    ax_arr2.add_patch(arrow2)

    ax3 = fig.add_subplot(gs[4])
    ax3.axis("off")
    eq_text = (
        r"$\mathsf{Focus\ score}$"
        + "\n\n"
        + r"$= \frac{"
        + f"{fi_values[0]:.2f} + {fi_values[3]:.2f}"
        + r"}{"
        + f"{fi_values[0]:.2f} + {fi_values[1]:.2f} + {fi_values[2]:.2f} + {fi_values[3]:.2f}"
        + r"}$"
        + "\n\n"
        + r"$= \mathbf{"
        + f"{focus_score:.3f}"
        + r"}$"
    )
    ax3.text(0.0, 0.5, eq_text, fontsize=16, va="center", ha="left", linespacing=2.2)

    plt.savefig(output_path, bbox_inches="tight", pad_inches=0.1)
    plt.close()


def plot_focus_comparison(results_df: pd.DataFrame, output_dir: Path, target_label: str):
    methods = ["gradcam", "shap", "sham"]
    means = [results_df[results_df["method"] == m]["focus_score"].mean() for m in methods]
    stds = [results_df[results_df["method"] == m]["focus_score"].std() for m in methods]

    plt.figure(figsize=(10, 6))
    bars = plt.bar([m.upper() for m in methods], means, yerr=stds, capsize=10, alpha=0.85)
    plt.title(f"BraTS2020 Focus Score Comparison ({target_label} target)")
    plt.ylabel("Focus Score")
    plt.ylim(0, 1.05)
    plt.grid(axis="y", linestyle="--", alpha=0.3)
    for bar, val in zip(bars, means):
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{val:.3f}", ha="center", va="bottom")
    plt.tight_layout()
    plt.savefig(output_dir / "focus_score_comparison.png", dpi=300)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="SHAM Focus Score Evaluation (BraTS2020)")
    parser.add_argument("--dataset_config", type=str, default="configs/datasets/brats2020.yaml")
    parser.add_argument("--model_config", type=str, default="configs/model.yaml")
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"])
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--threshold", type=float, default=0.4, help="Frozen threshold metadata from optimization")
    parser.add_argument("--gamma", type=float, default=0.9)
    parser.add_argument("--num_mosaics", type=int, default=70)
    parser.add_argument("--num_samples", type=int, default=None, help="Alias for --num_mosaics")
    parser.add_argument(
        "--target_label",
        type=str,
        default="all",
        choices=["all", "positive", "negative"],
        help="Target class to evaluate.",
    )
    parser.add_argument("--num_background", type=int, default=10, help="Number of train images for SHAP background")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", type=str, default="results/brats2020/focus_score")
    args = parser.parse_args()
    effective_num = args.num_samples if args.num_samples is not None else args.num_mosaics

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset_cfg = load_config(args.dataset_config)
    model_cfg = load_config(args.model_config)
    if dataset_cfg["name"] != "brats2020":
        raise ValueError(f"This script only supports brats2020, got {dataset_cfg['name']}")

    use_channel = int(dataset_cfg.get("processing", {}).get("use_channel", 1))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(
        model_name=model_cfg["model_name"],
        num_classes=dataset_cfg["num_classes"],
        weights_path=model_cfg["weights"]["brats2020_best"],
        device=str(device),
    )
    target_layer = get_target_layer(model, model_cfg["model_name"])

    image_dict = load_brats_images(args.dataset_config, args.split)
    transform = get_default_transforms()

    positive_paths = image_dict[1]
    negative_paths = image_dict[0]
    if len(positive_paths) < 2 or len(negative_paths) < 2:
        raise RuntimeError("Need at least 2 positive and 2 negative samples for focus mosaics.")

    bg_paths = collect_brats_train_background_images(
        args.dataset_config,
        num_background=args.num_background,
        seed=args.seed,
    )
    bg_tensors = []
    for p in bg_paths:
        _, t = load_and_prepare_image(p, transform, device, use_channel)
        bg_tensors.append(t)
    background_data = torch.cat(bg_tensors, dim=0)
    shap_explainer = create_sham_explainer(model, background_data, device)

    methods = ["gradcam", "shap", "sham"]
    rows = []
    details = {m: [] for m in methods}
    base_out = output_dir / "focus_score_avg"
    base_out.mkdir(parents=True, exist_ok=True)
    class_to_idx = {"negative": 0, "positive": 1}
    if args.target_label == "all":
        target_indices = [0, 1]
    else:
        target_indices = [class_to_idx[args.target_label]]

    class_names = {0: "negative", 1: "positive"}
    for target_cls_idx in target_indices:
        target_name = class_names[target_cls_idx]
        noise_name = class_names[1 - target_cls_idx]
        target_pool = image_dict[target_cls_idx]
        noise_pool = image_dict[1 - target_cls_idx]

        if len(target_pool) < 2 or len(noise_pool) < 2:
            continue

        for method in methods:
            (base_out / f"{method}_{target_name}").mkdir(parents=True, exist_ok=True)

        pbar = tqdm(total=effective_num, desc=f"Focus Score ({target_name} target)")
        count = 0
        while count < effective_num:
            targets = random.sample(target_pool, 2)
            noises = random.sample(noise_pool, 2)
            mosaic_paths = [targets[0], noises[0], noises[1], targets[1]]
            class_labels_layout = [target_name, noise_name, noise_name, target_name]

            mosaic_np = create_mosaic(mosaic_paths, transform, device, use_channel)
            mosaic_tensor = prepare_mosaic_tensor(mosaic_np, device)
            explain_class = target_cls_idx

            try:
                gc_hm, shap_hm = calculate_raw_heatmaps(
                    model, shap_explainer, mosaic_tensor, explain_class, target_layer, device
                )
                sham_hm = calculate_sham(gc_hm, shap_hm, alpha=args.alpha, gamma=args.gamma, denoise_threshold=0.1)
            except Exception:
                continue

            heatmaps = {"gradcam": normalize_heatmap(gc_hm), "shap": normalize_heatmap(shap_hm), "sham": sham_hm}
            for method in methods:
                hm = heatmaps[method]
                fi = compute_focus_values(hm)
                score = calculate_focus_score(fi)
                rows.append(
                    {
                        "sample_idx": count + 1,
                        "method": method,
                        "target_class": target_name,
                        "noise_class": noise_name,
                        "focus_score": score,
                    }
                )
                details[method].append(
                    {
                        "sample_idx": count + 1,
                        "target_class": target_name,
                        "noise_class": noise_name,
                        "focus_score": score,
                    }
                )
                if count < 5:
                    viz_path = base_out / f"{method}_{target_name}" / f"flow_{target_name}_{count}.png"
                    visualize_focus_score_flow(mosaic_np, hm, fi, score, class_labels_layout, viz_path)

            count += 1
            pbar.update(1)
        pbar.close()

    if not rows:
        raise RuntimeError("No focus score results generated.")

    df = pd.DataFrame(rows)
    df.to_csv(output_dir / "focus_score_per_image.csv", index=False)
    summary = df.groupby("method")["focus_score"].agg(["mean", "std"])
    summary.to_csv(output_dir / "summary_metrics.csv")
    summary_lines = []
    summary_lines.append("=" * 80)
    summary_lines.append(f"{'METHOD':<10} | {'CLASS':<10} | {'AVG FOCUS SCORE':<25}")
    summary_lines.append("-" * 80)
    for method in methods:
        method_data = details[method]
        if not method_data:
            continue
        method_df = pd.DataFrame(method_data)
        method_df.to_csv(base_out / f"focus_score_details_{method}.csv", index=False)
        grouped = method_df.groupby("target_class")["focus_score"].agg(["mean", "std"])
        for cls_name, row in grouped.iterrows():
            summary_lines.append(f"{method.upper():<10} | {cls_name:<10} | {row['mean']:.4f} ± {row['std']:.4f}")
    summary_lines.append("=" * 80)
    summary_text = "\n".join(summary_lines)
    with open(output_dir / "focus_score_final_summary.txt", "w") as f:
        f.write(summary_text)
    print("\n" + summary_text)
    pd.Series(
        {
            "dataset": dataset_cfg["name"],
            "split": args.split,
            "alpha": args.alpha,
            "threshold": args.threshold,
            "gamma": args.gamma,
            "num_mosaics_per_target": effective_num,
            "target_label": args.target_label,
            "num_background": args.num_background,
            "model_input_size": 224,
        }
    ).to_json(output_dir / "run_config.json", indent=2)
    plot_focus_comparison(df, output_dir, args.target_label)
    print(summary)
    print(f"[INFO] Results saved to {output_dir}")


if __name__ == "__main__":
    main()

