#!/usr/bin/env python3
"""
SHAM Focus Score evaluation for BRISC2025.

Mosaic layout:
    [Target] [Non-Target]
    [Non-Target] [Target]

Important: The model input is always resized to 224x224 (same as training config).
Aligned with ISLES2022 protocol: train split for SHAP background, run_config.json, etc.
"""

import argparse
import random
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from tqdm import tqdm
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision.transforms as transforms

# Add project root to path
sys.path.append(str(Path(__file__).resolve().parent.parent.parent.parent.parent))

# Import project modules
from src.core.model import load_model, get_target_layer
from src.core.sham import (
    create_sham_explainer,
    calculate_raw_heatmaps,
    calculate_sham,
    normalize_heatmap,
)
from src.utils.io_utils import load_config
from src.utils.preprocessing import get_default_transforms



def load_brisc_images(dataset_config, split: str = "test"):
    """Load BRISC images grouped by class from the specified split."""
    data_root = Path(dataset_config.get("data_root", "datasets/brisc2025"))
    classification_path = Path(dataset_config.get("classification_path", data_root / "classification_task"))
    seg_path = Path(dataset_config["segmentation_path"])

    classes = ["glioma", "meningioma", "pituitary", "no_tumor"]
    image_dict = {i: [] for i in range(len(classes))}

    if split == "test":
        test_images_dir = seg_path / "test" / "images"
        if test_images_dir.exists():
            for img_path in sorted(test_images_dir.glob("*.jpg")):
                fname = img_path.name
                for idx, cls_name in enumerate(classes):
                    if cls_name == "no_tumor":
                        continue
                    if f"_{cls_name[:2]}_" in fname:
                        image_dict[idx].append(str(img_path))
                        break

        no_tumor_dir = classification_path / "test" / "no_tumor"
        if no_tumor_dir.exists():
            for img_path in sorted(no_tumor_dir.glob("*.jpg")):
                image_dict[3].append(str(img_path))
    else:
        for idx, cls_name in enumerate(classes):
            split_dir = classification_path / split / cls_name
            if split_dir.exists():
                for img_path in sorted(split_dir.glob("*.jpg")):
                    image_dict[idx].append(str(img_path))

    return image_dict, classes


def collect_brisc_train_background_images(
    dataset_config: dict, num_background: int, seed: int
) -> list[str]:
    """Collect SHAP background images from BRISC train split."""
    data_root = Path(dataset_config.get("data_root", "datasets/brisc2025"))
    classification_path = Path(dataset_config.get("classification_path", data_root / "classification_task"))
    train_path = classification_path / "train"

    classes = ["glioma", "meningioma", "pituitary", "no_tumor"]
    image_paths = []

    for cls_name in classes:
        cls_dir = train_path / cls_name
        if cls_dir.exists():
            for img_path in sorted(cls_dir.glob("*.jpg")):
                image_paths.append(str(img_path))

    if len(image_paths) < num_background:
        raise RuntimeError(
            f"Requested num_background={num_background}, but only {len(image_paths)} train samples are available."
        )
    return random.Random(seed).sample(image_paths, num_background)

def load_and_prepare_image(image_path, transform, device):
    """Load single image and convert to tensor."""
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Unable to read image: {image_path}")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, (224, 224))
    
    image_np = image.copy()
    tensor = transform(image).unsqueeze(0).to(device)
    return image_np, tensor



def create_mosaic(image_paths, transform, device):
    """Create 2x2 mosaic from four image paths and return 448x448 numpy mosaic."""
    tiles = []
    for path in image_paths:
        image_np, _ = load_and_prepare_image(path, transform, device)
        tiles.append(image_np)
    top = np.concatenate((tiles[0], tiles[1]), axis=1)
    bottom = np.concatenate((tiles[2], tiles[3]), axis=1)
    mosaic = np.concatenate((top, bottom), axis=0)
    return mosaic


def prepare_mosaic_tensor(mosaic_np, device):
    """
    Convert 448x448 mosaic image to 224x224 tensor for model input.
    Keeps evaluation consistent with train/inference image size.
    """
    transform_norm = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    mosaic_pil = Image.fromarray(mosaic_np).resize((224, 224), Image.BILINEAR)
    mosaic_tensor = transform_norm(mosaic_pil).unsqueeze(0).to(device)
    return mosaic_tensor




def visualize_focus_score_flow(mosaic_img, full_heatmap, fi_values, focus_score, class_labels_layout, output_path):
    fig = plt.figure(figsize=(18, 5), dpi=300)
    gs = fig.add_gridspec(1, 5, width_ratios=[1, 0.15, 1, 0.15, 1.4], wspace=0.05)
    
    ax1 = fig.add_subplot(gs[0])
    ax1.imshow(mosaic_img)
    ax1.axis('off')
    
    ax1.text(112, -20, class_labels_layout[0], fontsize=13, ha='center', va='bottom', color='#333333')
    ax1.text(336, -20, class_labels_layout[1], fontsize=13, ha='center', va='bottom', color='#333333')
    ax1.text(112, 468, class_labels_layout[2], fontsize=13, ha='center', va='top', color='#333333')
    ax1.text(336, 468, class_labels_layout[3], fontsize=13, ha='center', va='top', color='#333333')

    ax_arr1 = fig.add_subplot(gs[1])
    ax_arr1.axis('off')
    arrow1 = patches.FancyArrowPatch((0.1, 0.5), (0.9, 0.5), transform=ax_arr1.transAxes,
                                     arrowstyle='simple,head_length=0.7,head_width=0.8,tail_width=0.3',
                                     facecolor='white', edgecolor='#2F4F4F', linewidth=1.5, mutation_scale=40)
    ax_arr1.add_patch(arrow1)

    ax2 = fig.add_subplot(gs[2])
    ax2.imshow(full_heatmap, cmap='viridis') 
    ax2.axis('off')
    
    ax2.text(20, 10, f"{fi_values[0]:.2f}", fontsize=13, ha="left", va="top")
    ax2.text(204, 10, f"{fi_values[1]:.2f}", fontsize=13, ha="right", va="top")
    ax2.text(20, 214, f"{fi_values[2]:.2f}", fontsize=13, ha="left", va="bottom")
    ax2.text(204, 214, f"{fi_values[3]:.2f}", fontsize=13, ha="right", va="bottom")

    ax_arr2 = fig.add_subplot(gs[3])
    ax_arr2.axis('off')
    arrow2 = patches.FancyArrowPatch((0.1, 0.5), (0.9, 0.5), transform=ax_arr2.transAxes,
                                     arrowstyle='simple,head_length=0.7,head_width=0.8,tail_width=0.3',
                                     facecolor='white', edgecolor='#2F4F4F', linewidth=1.5, mutation_scale=40)
    ax_arr2.add_patch(arrow2)

    ax3 = fig.add_subplot(gs[4])
    ax3.axis('off')
    
    eq_text = (
        r"$\mathsf{Focus\ score}$" + "\n\n"
        r"$= \frac{" + f"{fi_values[0]:.2f} + {fi_values[3]:.2f}" + r"}{" + 
        f"{fi_values[0]:.2f} + {fi_values[1]:.2f} + {fi_values[2]:.2f} + {fi_values[3]:.2f}" + r"}$" + "\n\n"
        r"$= \mathbf{" + f"{focus_score:.3f}" + r"}$"
    )
    ax3.text(0.0, 0.5, eq_text, fontsize=16, va='center', ha='left', linespacing=2.2)


    plt.savefig(output_path, bbox_inches='tight', pad_inches=0.1)
    plt.close()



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




def main():
    parser = argparse.ArgumentParser(description="SHAM Focus Score Evaluation (BRISC2025)")
    parser.add_argument("--dataset_config", type=str, default="configs/datasets/brisc2025.yaml")
    parser.add_argument("--model_config", type=str, default="configs/model.yaml")
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"])
    parser.add_argument("--alpha", type=float, default=0.70)
    parser.add_argument("--threshold", type=float, default=0.3, help="Frozen threshold metadata from optimization")
    parser.add_argument("--gamma", type=float, default=0.9)
    parser.add_argument("--num_mosaics", type=int, default=70)
    parser.add_argument("--num_samples", type=int, default=None, help="Alias for --num_mosaics")
    parser.add_argument(
        "--eval_class",
        type=str,
        default="all",
        choices=["all", "glioma", "meningioma", "pituitary", "no_tumor"],
        help="Which target class to evaluate: 'all' or a specific class",
    )
    parser.add_argument("--num_background", type=int, default=8, help="Number of train images for SHAP background")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", type=str, default="results/brisc2025/focus_score")
    args = parser.parse_args()
    effective_num = args.num_samples if args.num_samples is not None else args.num_mosaics

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset_cfg = load_config(args.dataset_config)
    model_cfg = load_config(args.model_config)
    if dataset_cfg["name"] != "brisc2025":
        raise ValueError(f"This script only supports brisc2025, got {dataset_cfg['name']}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(
        model_name=model_cfg["model_name"],
        num_classes=dataset_cfg["num_classes"],
        weights_path=model_cfg["weights"]["brisc2025_best"],
        device=str(device),
    )
    target_layer = get_target_layer(model, model_cfg["model_name"])

    image_dict, class_names = load_brisc_images(dataset_cfg, args.split)
    transform = get_default_transforms()

    print("\n[INFO] Initializing SHAP explainer...")
    bg_paths = collect_brisc_train_background_images(
        dataset_cfg,
        num_background=args.num_background,
        seed=args.seed,
    )
    bg_tensors = []
    for p in bg_paths:
        _, t = load_and_prepare_image(p, transform, device)
        bg_tensors.append(t)
    background_data = torch.cat(bg_tensors, dim=0)
    shap_explainer = create_sham_explainer(model, background_data, device)
    
    base_out = output_dir / "focus_score_avg"
    base_out.mkdir(parents=True, exist_ok=True)
    methods = ["gradcam", "shap", "sham"]
    details = {m: [] for m in methods}
    all_rows = []

    print(f"\n[INFO] Running focus score with model input size 224 ({effective_num} mosaics per target)")
    
    tumor_indices = [0, 1, 2]
    no_tumor_idx = 3
    class_to_idx = {name: idx for idx, name in enumerate(class_names)}
    if args.eval_class == "all":
        all_target_indices = [0, 1, 2, 3]
    else:
        all_target_indices = [class_to_idx[args.eval_class]]

    for target_cls_idx in all_target_indices:
        target_cls_name = class_names[target_cls_idx]
        noise_candidates = [no_tumor_idx] if target_cls_idx != no_tumor_idx else tumor_indices

        if len(image_dict[target_cls_idx]) < 2:
            print(f"[WARN] Not enough images for target={target_cls_name}. Skipping.")
            continue

        for m in methods:
            (base_out / f"{m}_{target_cls_name}").mkdir(parents=True, exist_ok=True)

        pbar = tqdm(total=effective_num, desc=f"Processing {target_cls_name}")
        count = 0
        while count < effective_num:
            noise_cls_idx = random.choice(noise_candidates)
            if len(image_dict[noise_cls_idx]) < 2:
                continue

            targets = random.sample(image_dict[target_cls_idx], 2)
            noises = random.sample(image_dict[noise_cls_idx], 2)
            noise_cls_name = class_names[noise_cls_idx]

            mosaic_paths = [targets[0], noises[0], noises[1], targets[1]]
            class_labels_layout = [target_cls_name, noise_cls_name, noise_cls_name, target_cls_name]

            mosaic_np = create_mosaic(mosaic_paths, transform, device)
            mosaic_tensor = prepare_mosaic_tensor(mosaic_np, device)
            explain_class = target_cls_idx

            try:
                gc_hm, shap_hm = calculate_raw_heatmaps(
                    model, shap_explainer, mosaic_tensor, explain_class, target_layer, device
                )
                sham_hm = calculate_sham(
                    gc_hm, shap_hm, alpha=args.alpha, gamma=args.gamma, denoise_threshold=0.1
                )
            except Exception as exc:
                print(f"[WARN] Heatmap failure: {exc}")
                continue

            heatmaps = {
                "gradcam": normalize_heatmap(gc_hm),
                "shap": normalize_heatmap(shap_hm),
                "sham": sham_hm,
            }

            for m in methods:
                hm = heatmaps[m]
                fi = compute_focus_values(hm)
                score = calculate_focus_score(fi)
                details[m].append(
                    {
                        "sample_idx": count + 1,
                        "target_class": target_cls_name,
                        "noise_class": noise_cls_name,
                        "focus_score": score,
                    }
                )
                all_rows.append(
                    {
                        "sample_idx": count + 1,
                        "method": m,
                        "target_class": target_cls_name,
                        "noise_class": noise_cls_name,
                        "focus_score": score,
                    }
                )
                if count < 5:
                    viz_path = base_out / f"{m}_{target_cls_name}" / f"flow_{target_cls_name}_{count}.png"
                    visualize_focus_score_flow(mosaic_np, hm, fi, score, class_labels_layout, viz_path)

            count += 1
            pbar.update(1)
        pbar.close()
    
    if not all_rows:
        raise RuntimeError("No focus score results generated.")

    df_all = pd.DataFrame(all_rows)
    df_all.to_csv(output_dir / "focus_score_per_image.csv", index=False)

    summary_lines = []
    summary_lines.append("=" * 80)
    summary_lines.append(f"{'METHOD':<10} | {'CLASS':<15} | {'AVG FOCUS SCORE':<25}")
    summary_lines.append("-" * 80)

    for m in methods:
        data = details[m]
        if not data:
            continue
        df = pd.DataFrame(data)
        df.to_csv(base_out / f"focus_score_details_{m}.csv", index=False)
        grouped = df.groupby("target_class")["focus_score"].agg(["mean", "std"])
        for cls_name, row in grouped.iterrows():
            summary_lines.append(f"{m.upper():<10} | {cls_name:<15} | {row['mean']:.4f} ± {row['std']:.4f}")

    summary_lines.append("=" * 80)
    summary_text = "\n".join(summary_lines)
    print("\n" + summary_text)

    with open(output_dir / "focus_score_final_summary.txt", "w") as f:
        f.write(summary_text)

    pd.Series(
        {
            "dataset": dataset_cfg["name"],
            "split": args.split,
            "alpha": args.alpha,
            "threshold": args.threshold,
            "gamma": args.gamma,
            "num_mosaics_per_target": effective_num,
            "eval_class": args.eval_class,
            "num_background": args.num_background,
            "model_input_size": 224,
        }
    ).to_json(output_dir / "run_config.json", indent=2)

    summary_df = df_all.groupby("method")["focus_score"].agg(["mean", "std"])
    summary_df.to_csv(output_dir / "summary_metrics.csv")
    print(summary_df)
    print(f"[INFO] Results saved to {output_dir}")


if __name__ == "__main__":
    main()
