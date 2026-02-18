#!/usr/bin/env python3
"""
SHAM Insertion/Deletion AUC evaluation for ISLES2022 stratified dataset.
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
from scipy.ndimage import gaussian_filter
from tqdm import tqdm

matplotlib.use("Agg")

sys.path.append(str(Path(__file__).resolve().parent.parent.parent.parent.parent))

from src.core.isles2022_loader import get_isles2022_stratified_dataloaders
from src.core.model import get_target_layer, load_model
from src.core.sham import calculate_raw_heatmaps, calculate_sham, create_sham_explainer, normalize_heatmap
from src.utils.io_utils import load_config
from src.utils.preprocessing import get_default_transforms


def auc_trapz(y, dx=None):
    if hasattr(np, "trapezoid"):
        return float(np.trapezoid(y, dx=dx))
    return float(np.trapz(y, dx=dx))


def collect_isles_images_by_label(
    dataset_config_path: str,
    split: str,
    num_images: int,
    seed: int,
    eval_label: str,
) -> list[tuple[str, int]]:
    _, val_loader, test_loader = get_isles2022_stratified_dataloaders(
        dataset_config_path=dataset_config_path,
        batch_size=1,
        num_workers=4,
    )
    dataset = {"val": val_loader.dataset, "test": test_loader.dataset}[split]
    df = dataset.df
    root = dataset.dataset_root

    if eval_label == "positive":
        selected_df = df[df["label"] == 1]
    elif eval_label == "negative":
        selected_df = df[df["label"] == 0]
    else:
        selected_df = df

    image_records = []
    for _, row in selected_df.iterrows():
        img_path = root / row["image_path"]
        if img_path.exists():
            image_records.append((str(img_path), int(row["label"])))

    if len(image_records) < num_images:
        raise RuntimeError(
            f"Requested num_images={num_images}, but only {len(image_records)} samples are available for eval_label={eval_label} in {split}."
        )
    return random.Random(seed).sample(image_records, num_images)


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


def load_and_prepare_image(image_path: str, transform, device):
    image = cv2.imread(image_path)
    if image is None:
        return None, None
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, (224, 224))
    tensor = transform(image).unsqueeze(0).to(device)
    return image, tensor


def get_model_prediction(model, tensor):
    with torch.no_grad():
        outputs = model(tensor)
        probs = torch.softmax(outputs, dim=1)
        pred_idx = torch.argmax(probs, dim=1).item()
        pred_prob = probs[0, pred_idx].item()
    return pred_idx, pred_prob


def compute_insertion_deletion_auc(model, image_tensor, heatmap, pred_class, device, steps=50):
    img_np = image_tensor.cpu().numpy()[0]
    blurred_np = np.stack([gaussian_filter(img_np[c], sigma=7) for c in range(3)], axis=0)
    baseline_tensor = torch.from_numpy(blurred_np).unsqueeze(0).to(device)

    patch_size = 16
    grid_size = 224 // patch_size
    patches = []
    for r in range(grid_size):
        for c in range(grid_size):
            r_s, r_e = r * patch_size, (r + 1) * patch_size
            c_s, c_e = c * patch_size, (c + 1) * patch_size
            patches.append({"score": float(heatmap[r_s:r_e, c_s:c_e].sum()), "coords": (r_s, r_e, c_s, c_e)})
    coords_order = [p["coords"] for p in sorted(patches, key=lambda x: x["score"], reverse=True)]

    with torch.no_grad():
        original_prob = torch.softmax(model(image_tensor), dim=1)[0, pred_class].item()

    @torch.no_grad()
    def get_score_relative(tensor):
        prob = torch.softmax(model(tensor), dim=1)[0, pred_class].item()
        return prob / (original_prob + 1e-8)

    chunks = np.array_split(coords_order, steps)

    insertion_scores = [get_score_relative(baseline_tensor)]
    cur_ins = baseline_tensor.clone()
    for chunk in chunks:
        for (r_s, r_e, c_s, c_e) in chunk:
            cur_ins[0, :, r_s:r_e, c_s:c_e] = image_tensor[0, :, r_s:r_e, c_s:c_e]
        insertion_scores.append(get_score_relative(cur_ins))

    deletion_scores = [get_score_relative(image_tensor)]
    cur_del = image_tensor.clone()
    for chunk in chunks:
        for (r_s, r_e, c_s, c_e) in chunk:
            cur_del[0, :, r_s:r_e, c_s:c_e] = baseline_tensor[0, :, r_s:r_e, c_s:c_e]
        deletion_scores.append(get_score_relative(cur_del))

    ins_auc = auc_trapz(insertion_scores, dx=1 / steps)
    del_auc = auc_trapz(deletion_scores, dx=1 / steps)
    return ins_auc, del_auc, insertion_scores, deletion_scores


def plot_combined_curves(results, methods, output_dir: Path):
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    for method in methods:
        curves = [r["ins_curve"] for r in results if r["method"] == method]
        if not curves:
            continue
        avg_curve = np.mean(curves, axis=0)
        plt.plot(np.linspace(0, 1, len(avg_curve)), avg_curve, label=method.upper(), linewidth=2)
    plt.title("Insertion (higher is better)")
    plt.xlabel("% Pixels Added")
    plt.ylabel("Relative Probability")
    plt.grid(True, alpha=0.3)
    plt.legend()

    plt.subplot(1, 2, 2)
    for method in methods:
        curves = [r["del_curve"] for r in results if r["method"] == method]
        if not curves:
            continue
        avg_curve = np.mean(curves, axis=0)
        plt.plot(np.linspace(0, 1, len(avg_curve)), avg_curve, label=method.upper(), linewidth=2)
    plt.title("Deletion (lower is better)")
    plt.xlabel("% Pixels Removed")
    plt.ylabel("Relative Probability")
    plt.grid(True, alpha=0.3)
    plt.legend()

    plt.tight_layout()
    plt.savefig(output_dir / "auc_curves_comparison.png", dpi=300)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="ISLES2022 Insertion/Deletion AUC")
    parser.add_argument("--model_config", default="configs/model.yaml")
    parser.add_argument("--dataset_config", default="configs/datasets/isles2022_stratified.yaml")
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument(
        "--eval_label",
        default="positive",
        choices=["positive", "negative", "all"],
        help="Select GT label pool to evaluate. Explanations are always generated for model predictions.",
    )
    parser.add_argument("--alpha", type=float, default=0.6, help="Frozen default from optimization")
    parser.add_argument("--threshold", type=float, default=0.25, help="Frozen threshold metadata from optimization")
    parser.add_argument("--gamma", type=float, default=0.9)
    parser.add_argument("--num_images", type=int, default=70)
    parser.add_argument("--num_samples", type=int, default=None, help="Alias for --num_images")
    parser.add_argument("--num_background", type=int, default=10, help="Number of train images for SHAP background")
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--output_dir", default="results/isles2022_stratified/insertion_deletion_auc")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    effective_num = args.num_samples if args.num_samples is not None else args.num_images

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset_cfg = load_config(args.dataset_config)
    model_cfg = load_config(args.model_config)
    if dataset_cfg["name"] != "isles2022_stratified":
        raise ValueError(f"This script only supports isles2022_stratified, got {dataset_cfg['name']}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(
        model_name=model_cfg["model_name"],
        num_classes=dataset_cfg["num_classes"],
        weights_path=model_cfg["weights"]["isles2022_stratified_best"],
        device=str(device),
    )
    target_layer = get_target_layer(model, model_cfg["model_name"])

    images = collect_isles_images_by_label(
        args.dataset_config,
        args.split,
        effective_num,
        args.seed,
        args.eval_label,
    )
    transform = get_default_transforms()
    bg_paths = collect_isles_train_background_images(
        args.dataset_config,
        num_background=args.num_background,
        seed=args.seed,
    )
    bg_tensors = []
    for p in bg_paths:
        _, t = load_and_prepare_image(p, transform, device)
        if t is not None:
            bg_tensors.append(t)
    if not bg_tensors:
        raise RuntimeError("No valid train background images were loaded for SHAP explainer.")
    background_data = torch.cat(bg_tensors, dim=0)
    shap_explainer = create_sham_explainer(model, background_data, device)

    methods = ["gradcam", "shap", "sham"]
    rows = []
    for img_path, gt_label in tqdm(images, desc="Insertion/Deletion"):
        _, img_tensor = load_and_prepare_image(img_path, transform, device)
        if img_tensor is None:
            continue

        pred_idx, _ = get_model_prediction(model, img_tensor)
        gc_hm, shap_hm = calculate_raw_heatmaps(model, shap_explainer, img_tensor, pred_idx, target_layer, device)
        sham_hm = calculate_sham(gc_hm, shap_hm, alpha=args.alpha, gamma=args.gamma)

        heatmaps = {
            "gradcam": normalize_heatmap(gc_hm),
            "shap": normalize_heatmap(shap_hm),
            "sham": sham_hm,
        }

        for method in methods:
            hm = heatmaps[method].copy()
            if method == "sham" and hm.max() > 0:
                hm[hm < 0.1 * hm.max()] = 0
            ins_auc, del_auc, ins_curve, del_curve = compute_insertion_deletion_auc(
                model, img_tensor, hm, pred_idx, device, steps=args.steps
            )
            rows.append(
                {
                    "image": Path(img_path).name,
                    "method": method,
                    "gt_label": gt_label,
                    "pred_class": pred_idx,
                    "insertion_auc": ins_auc,
                    "deletion_auc": del_auc,
                    "ins_curve": ins_curve,
                    "del_curve": del_curve,
                }
            )

    if not rows:
        raise RuntimeError("No insertion/deletion results generated.")

    csv_rows = [{k: v for k, v in row.items() if "curve" not in k} for row in rows]
    pd.DataFrame(csv_rows).to_csv(output_dir / "auc_results.csv", index=False)

    summary_df = pd.DataFrame(csv_rows)
    summary = summary_df.groupby("method")[["insertion_auc", "deletion_auc"]].agg(["mean", "std"])
    summary.to_csv(output_dir / "summary_metrics.csv")
    pd.Series(
        {
            "dataset": dataset_cfg["name"],
            "split": args.split,
            "eval_label": args.eval_label,
            "alpha": args.alpha,
            "threshold": args.threshold,
            "gamma": args.gamma,
            "num_images": len(images),
            "num_background": args.num_background,
            "steps": args.steps,
        }
    ).to_json(output_dir / "run_config.json", indent=2)
    plot_combined_curves(rows, methods, output_dir)
    print(summary)
    print(f"[INFO] Results saved to {output_dir}")


if __name__ == "__main__":
    main()
