#!/usr/bin/env python3
"""
SHAM Insertion/Deletion AUC evaluation for BraTS2020.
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

from src.core.model import get_target_layer, load_model
from src.core.sham import calculate_raw_heatmaps, calculate_sham, create_sham_explainer, normalize_heatmap
from src.utils.io_utils import load_config
from src.utils.preprocessing import get_default_transforms

try:
    from .evaluate_fidelity import (
        collect_brats_images_by_label,
        collect_brats_train_background_images,
        load_and_prepare_image,
        get_model_prediction,
    )
except ImportError:
    from evaluate_fidelity import (
        collect_brats_images_by_label,
        collect_brats_train_background_images,
        load_and_prepare_image,
        get_model_prediction,
    )


def auc_trapz(y, dx=None):
    if hasattr(np, "trapezoid"):
        return float(np.trapezoid(y, dx=dx))
    return float(np.trapz(y, dx=dx))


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


def write_detailed_summary(
    results_df: pd.DataFrame,
    output_dir: Path,
    dataset_name: str,
    split: str,
    eval_label: str,
    alpha: float,
    threshold: float,
    gamma: float,
    steps: int,
):
    summary_lines = []
    summary_lines.append("=" * 96)
    summary_lines.append("BraTS2020 Insertion/Deletion Summary")
    summary_lines.append("=" * 96)
    summary_lines.append(f"Dataset    : {dataset_name}")
    summary_lines.append(f"Split      : {split}")
    summary_lines.append(f"Eval label : {eval_label}")
    summary_lines.append(f"Alpha      : {alpha}")
    summary_lines.append(f"Threshold  : {threshold}")
    summary_lines.append(f"Gamma      : {gamma}")
    summary_lines.append(f"Steps      : {steps}")
    summary_lines.append("-" * 96)

    grouped_overall = results_df.groupby("method")[["insertion_auc", "deletion_auc"]].agg(["mean", "std"])
    for method in ["gradcam", "shap", "sham"]:
        if method not in grouped_overall.index:
            continue
        row = grouped_overall.loc[method]
        summary_lines.append(
            f"{method.upper():<8} | "
            f"InsertionAUC={row[('insertion_auc', 'mean')]:.4f} +- {row[('insertion_auc', 'std')]:.4f} | "
            f"DeletionAUC={row[('deletion_auc', 'mean')]:.4f} +- {row[('deletion_auc', 'std')]:.4f}"
        )

    summary_lines.append("-" * 96)
    summary_lines.append("By GT label")
    grouped_by_gt = results_df.groupby(["gt_label", "method"])[["insertion_auc", "deletion_auc"]].agg(["mean", "std"]).reset_index()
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
                f"InsertionAUC={row[('insertion_auc', 'mean')]:.4f} | "
                f"DeletionAUC={row[('deletion_auc', 'mean')]:.4f}"
            )

    summary_lines.append("=" * 96)
    summary_text = "\n".join(summary_lines)
    with open(output_dir / "insertion_deletion_final_summary.txt", "w") as f:
        f.write(summary_text)


def main():
    parser = argparse.ArgumentParser(description="BraTS2020 Insertion/Deletion AUC")
    parser.add_argument("--model_config", default="configs/model.yaml")
    parser.add_argument("--dataset_config", default="configs/datasets/brats2020.yaml")
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--eval_label", default="all", choices=["positive", "negative", "all"])
    parser.add_argument("--alpha", type=float, default=0.5, help="Frozen default from optimization")
    parser.add_argument("--threshold", type=float, default=0.4, help="Frozen threshold metadata from optimization")
    parser.add_argument("--gamma", type=float, default=0.9)
    parser.add_argument("--num_images", type=int, default=70)
    parser.add_argument("--num_samples", type=int, default=None, help="Alias for --num_images")
    parser.add_argument("--num_background", type=int, default=10, help="Number of train images for SHAP background")
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--output_dir", default="results/brats2020/insertion_deletion_auc")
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
    for img_path, gt_label in tqdm(images, desc="Insertion/Deletion"):
        _, img_tensor = load_and_prepare_image(img_path, transform, device, use_channel)
        if img_tensor is None:
            continue

        pred_idx, pred_prob, pred_logit = get_model_prediction(model, img_tensor)
        gc_hm, shap_hm = calculate_raw_heatmaps(model, shap_explainer, img_tensor, pred_idx, target_layer, device)
        sham_hm = calculate_sham(gc_hm, shap_hm, alpha=args.alpha, gamma=args.gamma)
        heatmaps = {"gradcam": normalize_heatmap(gc_hm), "shap": normalize_heatmap(shap_hm), "sham": sham_hm}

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
                    "pred_prob": pred_prob,
                    "pred_logit": pred_logit,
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
    summary_by_gt = summary_df.groupby(["gt_label", "method"])[["insertion_auc", "deletion_auc"]].agg(["mean", "std"])
    summary_by_gt.to_csv(output_dir / "summary_by_gt_label.csv")
    summary_by_pred = summary_df.groupby(["pred_class", "method"])[["insertion_auc", "deletion_auc"]].agg(["mean", "std"])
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
            "steps": args.steps,
        }
    ).to_json(output_dir / "run_config.json", indent=2)
    write_detailed_summary(
        results_df=summary_df,
        output_dir=output_dir,
        dataset_name=dataset_cfg["name"],
        split=args.split,
        eval_label=args.eval_label,
        alpha=args.alpha,
        threshold=args.threshold,
        gamma=args.gamma,
        steps=args.steps,
    )
    plot_combined_curves(rows, methods, output_dir)
    print(summary)
    print(f"[INFO] Results saved to {output_dir}")


if __name__ == "__main__":
    main()

