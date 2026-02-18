#!/usr/bin/env python3
"""
SHAM Faithfulness/Fidelity evaluation for ISLES2022 stratified dataset.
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
import torchvision.transforms.functional as F
from scipy.stats import spearmanr
from tqdm import tqdm

matplotlib.use("Agg")

sys.path.append(str(Path(__file__).resolve().parent.parent.parent.parent.parent))

from src.core.isles2022_loader import get_isles2022_stratified_dataloaders
from src.core.model import get_target_layer, load_model
from src.core.sham import calculate_raw_heatmaps, calculate_sham, create_sham_explainer, normalize_heatmap
from src.utils.io_utils import load_config
from src.utils.preprocessing import get_default_transforms


def auc_trapz(y, x):
    if hasattr(np, "trapezoid"):
        return float(np.trapezoid(y, x))
    return float(np.trapz(y, x))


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


def main():
    parser = argparse.ArgumentParser(description="ISLES2022 Faithfulness and Fidelity")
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
    parser.add_argument("--output_dir", default="results/isles2022_stratified/fidelity_faithfulness")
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
    for img_path, gt_label in tqdm(images, desc="Fidelity/Faithfulness"):
        _, img_tensor = load_and_prepare_image(img_path, transform, device)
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
    pd.Series(
        {
            "dataset": dataset_cfg["name"],
            "split": args.split,
            "eval_label": args.eval_label,
            "alpha": args.alpha,
            "threshold": args.threshold,
            "num_images": len(images),
            "num_background": args.num_background,
        }
    ).to_json(output_dir / "run_config.json", indent=2)
    plot_metrics_summary(df, output_dir)
    print(summary)
    print(f"[INFO] Results saved to {output_dir}")


if __name__ == "__main__":
    main()
