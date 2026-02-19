#!/usr/bin/env python3
"""
SHAM Faithfulness/Fidelity evaluation for BraTS2020.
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
import torchvision.transforms.functional as F
from scipy.stats import spearmanr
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


def auc_trapz(y, x):
    if hasattr(np, "trapezoid"):
        return float(np.trapezoid(y, x))
    return float(np.trapz(y, x))


def collect_brats_images_by_label(
    dataset_config_path: str,
    split: str,
    num_images: int,
    seed: int,
    eval_label: str,
) -> list[tuple[str, int]]:
    _, val_loader, test_loader = get_brats2020_dataloaders(
        dataset_config_path=dataset_config_path,
        batch_size=1,
        num_workers=4,
    )
    dataset = {"val": val_loader.dataset, "test": test_loader.dataset}[split]
    df = dataset.df
    hdf5_dir = dataset.hdf5_dir

    if eval_label == "positive":
        selected_df = df[df["target"] == 1]
    elif eval_label == "negative":
        selected_df = df[df["target"] == 0]
    else:
        selected_df = df

    image_records = []
    for _, row in selected_df.iterrows():
        h5_path = hdf5_dir / f"volume_{int(row['volume'])}_slice_{int(row['slice'])}.h5"
        if h5_path.exists():
            image_records.append((str(h5_path), int(row["target"])))

    if len(image_records) < num_images:
        raise RuntimeError(
            f"Requested num_images={num_images}, but only {len(image_records)} samples are available for "
            f"eval_label={eval_label} in {split}."
        )
    return random.Random(seed).sample(image_records, num_images)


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
    tensor = transform(image).unsqueeze(0).to(device)
    return image, tensor


def get_model_prediction(model, tensor):
    with torch.no_grad():
        outputs = model(tensor)
        probs = torch.softmax(outputs, dim=1)
        pred_idx = torch.argmax(probs, dim=1).item()
        logit = outputs[0, pred_idx].item()
    return pred_idx, probs[0, pred_idx].item(), logit


def compute_faithfulness(model, image_tensor, heatmap, pred_class, original_logit, num_iterations=200, grid_size=14):
    img_size = 224
    patch_size = img_size // grid_size
    num_patches = grid_size * grid_size
    blurred_tensor = F.gaussian_blur(image_tensor, kernel_size=(21, 21), sigma=(7.0, 7.0))

    attribution_sums = []
    logit_diffs = []
    subset_sizes = [0.1, 0.2, 0.3, 0.4, 0.5]
    iterations_per_size = max(1, num_iterations // len(subset_sizes))

    for size in subset_sizes:
        n = int(num_patches * size)
        for _ in range(iterations_per_size):
            patch_indices = np.random.choice(num_patches, size=n, replace=False)
            perturbed = image_tensor.clone()
            attr_sum = 0.0
            for idx in patch_indices:
                r = idx // grid_size
                c = idx % grid_size
                r_s, r_e = r * patch_size, (r + 1) * patch_size
                c_s, c_e = c * patch_size, (c + 1) * patch_size
                perturbed[0, :, r_s:r_e, c_s:c_e] = blurred_tensor[0, :, r_s:r_e, c_s:c_e]
                attr_sum += float(heatmap[r_s:r_e, c_s:c_e].sum())

            with torch.no_grad():
                pert_logit = model(perturbed)[0, pred_class].item()
            attribution_sums.append(attr_sum)
            logit_diffs.append(original_logit - pert_logit)

    if np.std(attribution_sums) > 1e-6 and np.std(logit_diffs) > 1e-6:
        corr, _ = spearmanr(attribution_sums, logit_diffs)
        return float(corr)
    return 0.0


def compute_fidelity(model, image_tensor, heatmap, pred_class, original_prob, device):
    top_k_percentiles = [5, 10, 15, 20, 25, 30, 35, 40, 45, 50]
    blurred_tensor = F.gaussian_blur(image_tensor, kernel_size=(21, 21), sigma=(7.0, 7.0))
    score_fid_list, decision_fid_list = [], []

    for percentile in top_k_percentiles:
        threshold = np.percentile(heatmap, 100 - percentile)
        mask = (heatmap >= threshold).astype(np.float32)
        mask_t = torch.from_numpy(mask).unsqueeze(0).unsqueeze(0).to(device)
        soft_mask = F.gaussian_blur(mask_t, kernel_size=(11, 11), sigma=(1.5, 1.5)).expand(1, 3, 224, 224)
        masked_tensor = image_tensor * soft_mask + blurred_tensor * (1.0 - soft_mask)

        with torch.no_grad():
            probs = torch.softmax(model(masked_tensor), dim=1).cpu().numpy()[0]
        masked_prob = probs[pred_class]
        masked_class = int(np.argmax(probs))

        score_fid_list.append(1.0 - abs(original_prob - masked_prob))
        decision_fid_list.append(1.0 if masked_class == pred_class else 0.0)

    x = np.array(top_k_percentiles) / 100.0
    dx = x[-1] - x[0]
    score_auc = float(auc_trapz(score_fid_list, x) / dx) if dx > 0 else float(score_fid_list[0])
    decision_auc = float(auc_trapz(decision_fid_list, x) / dx) if dx > 0 else float(decision_fid_list[0])
    return score_auc, decision_auc


def plot_metrics_summary(results_df: pd.DataFrame, output_dir: Path):
    methods = results_df["method"].unique()
    metrics = ["faithfulness", "score_fidelity", "decision_fidelity"]
    for metric in metrics:
        means, stds = [], []
        for method in methods:
            sub = results_df[results_df["method"] == method]
            means.append(sub[metric].mean())
            stds.append(sub[metric].std())
        plt.figure(figsize=(10, 6))
        bars = plt.bar(methods, means, yerr=stds, capsize=10, alpha=0.85)
        plt.title(f"{metric.replace('_', ' ').title()} Comparison")
        plt.ylabel("Score / AUC")
        plt.ylim(-0.1, 1.1)
        plt.grid(axis="y", linestyle="--", alpha=0.3)
        for bar, val in zip(bars, means):
            plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{val:.3f}", ha="center", va="bottom")
        plt.tight_layout()
        plt.savefig(output_dir / f"{metric}_comparison.png", dpi=300)
        plt.close()


def write_detailed_summary(
    results_df: pd.DataFrame,
    output_dir: Path,
    dataset_name: str,
    split: str,
    eval_label: str,
    alpha: float,
    threshold: float,
    gamma: float,
):
    summary_lines = []
    summary_lines.append("=" * 96)
    summary_lines.append("BraTS2020 Fidelity/Faithfulness Summary")
    summary_lines.append("=" * 96)
    summary_lines.append(f"Dataset    : {dataset_name}")
    summary_lines.append(f"Split      : {split}")
    summary_lines.append(f"Eval label : {eval_label}")
    summary_lines.append(f"Alpha      : {alpha}")
    summary_lines.append(f"Threshold  : {threshold}")
    summary_lines.append(f"Gamma      : {gamma}")
    summary_lines.append("-" * 96)

    grouped_overall = results_df.groupby("method")[["faithfulness", "score_fidelity", "decision_fidelity"]].agg(
        ["mean", "std"]
    )
    for method in ["gradcam", "shap", "sham"]:
        if method not in grouped_overall.index:
            continue
        row = grouped_overall.loc[method]
        summary_lines.append(
            f"{method.upper():<8} | "
            f"Faith={row[('faithfulness', 'mean')]:.4f} +- {row[('faithfulness', 'std')]:.4f} | "
            f"ScoreFid={row[('score_fidelity', 'mean')]:.4f} +- {row[('score_fidelity', 'std')]:.4f} | "
            f"DecFid={row[('decision_fidelity', 'mean')]:.4f} +- {row[('decision_fidelity', 'std')]:.4f}"
        )

    summary_lines.append("-" * 96)
    summary_lines.append("By GT label")
    grouped_by_gt = (
        results_df.groupby(["gt_label", "method"])[["faithfulness", "score_fidelity", "decision_fidelity"]]
        .agg(["mean", "std"])
        .reset_index()
    )
    for gt in sorted(grouped_by_gt["gt_label"].unique()):
        summary_lines.append(f"  gt_label={gt}")
        sub = grouped_by_gt[grouped_by_gt["gt_label"] == gt]
        for method in ["gradcam", "shap", "sham"]:
            row = sub[sub["method"] == method]
            if row.empty:
                continue
            row = row.iloc[0]
            summary_lines.append(
                f"    {method.upper():<8} | "
                f"Faith={row[('faithfulness', 'mean')]:.4f} | "
                f"ScoreFid={row[('score_fidelity', 'mean')]:.4f} | "
                f"DecFid={row[('decision_fidelity', 'mean')]:.4f}"
            )

    summary_lines.append("=" * 96)
    summary_text = "\n".join(summary_lines)
    with open(output_dir / "fidelity_faithfulness_final_summary.txt", "w") as f:
        f.write(summary_text)


def main():
    parser = argparse.ArgumentParser(description="BraTS2020 Faithfulness and Fidelity")
    parser.add_argument("--model_config", default="configs/model.yaml")
    parser.add_argument("--dataset_config", default="configs/datasets/brats2020.yaml")
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument(
        "--eval_label",
        default="all",
        choices=["positive", "negative", "all"],
        help="Select GT label pool to evaluate. Explanations are generated for model predictions.",
    )
    parser.add_argument("--alpha", type=float, default=0.5, help="Frozen default from optimization")
    parser.add_argument("--threshold", type=float, default=0.4, help="Frozen threshold metadata from optimization")
    parser.add_argument("--gamma", type=float, default=0.9)
    parser.add_argument("--num_images", type=int, default=70)
    parser.add_argument("--num_samples", type=int, default=None, help="Alias for --num_images")
    parser.add_argument("--num_background", type=int, default=10, help="Number of train images for SHAP background")
    parser.add_argument("--output_dir", default="results/brats2020/fidelity_faithfulness")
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

    images = collect_brats_images_by_label(
        args.dataset_config,
        args.split,
        effective_num,
        args.seed,
        args.eval_label,
    )

    transform = get_default_transforms()
    bg_paths = collect_brats_train_background_images(
        args.dataset_config,
        num_background=args.num_background,
        seed=args.seed,
    )
    bg_tensors = []
    for p in bg_paths:
        _, t = load_and_prepare_image(p, transform, device, use_channel)
        if t is not None:
            bg_tensors.append(t)
    if not bg_tensors:
        raise RuntimeError("No valid train background images were loaded for SHAP explainer.")
    background_data = torch.cat(bg_tensors, dim=0)
    shap_explainer = create_sham_explainer(model, background_data, device)

    methods = ["gradcam", "shap", "sham"]
    rows = []
    for img_path, gt_label in tqdm(images, desc="Fidelity/Faithfulness"):
        _, img_tensor = load_and_prepare_image(img_path, transform, device, use_channel)
        if img_tensor is None:
            continue
        pred_idx, pred_prob, pred_logit = get_model_prediction(model, img_tensor)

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
            faith = compute_faithfulness(model, img_tensor, hm, pred_idx, pred_logit)
            score_fid, decision_fid = compute_fidelity(model, img_tensor, hm, pred_idx, pred_prob, device)
            rows.append(
                {
                    "image": Path(img_path).name,
                    "method": method,
                    "gt_label": gt_label,
                    "pred_class": pred_idx,
                    "pred_prob": pred_prob,
                    "pred_logit": pred_logit,
                    "faithfulness": faith,
                    "score_fidelity": score_fid,
                    "decision_fidelity": decision_fid,
                }
            )

    if not rows:
        raise RuntimeError("No fidelity results generated.")

    df = pd.DataFrame(rows)
    df.to_csv(output_dir / "full_results.csv", index=False)
    summary = df.groupby("method")[["faithfulness", "score_fidelity", "decision_fidelity"]].agg(["mean", "std"])
    summary.to_csv(output_dir / "summary_metrics.csv")
    summary_by_gt = df.groupby(["gt_label", "method"])[["faithfulness", "score_fidelity", "decision_fidelity"]].agg(
        ["mean", "std"]
    )
    summary_by_gt.to_csv(output_dir / "summary_by_gt_label.csv")
    summary_by_pred = df.groupby(["pred_class", "method"])[["faithfulness", "score_fidelity", "decision_fidelity"]].agg(
        ["mean", "std"]
    )
    summary_by_pred.to_csv(output_dir / "summary_by_pred_class.csv")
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
        }
    ).to_json(output_dir / "run_config.json", indent=2)
    write_detailed_summary(
        results_df=df,
        output_dir=output_dir,
        dataset_name=dataset_cfg["name"],
        split=args.split,
        eval_label=args.eval_label,
        alpha=args.alpha,
        threshold=args.threshold,
        gamma=args.gamma,
    )
    plot_metrics_summary(df, output_dir)
    print(summary)
    print(f"[INFO] Results saved to {output_dir}")


if __name__ == "__main__":
    main()

