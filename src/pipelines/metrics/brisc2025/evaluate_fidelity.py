#!/usr/bin/env python3
"""
SHAM Faithfulness and Fidelity Evaluation for BRISC2025

Measurements:
1. Faithfulness Correlation (Spearman): Correlation between patch importance and logit drop.
2. Score Fidelity (AUC): Prediction probability preservation when masking (insertion).
3. Decision Fidelity (AUC): Classification label preservation when masking.
"""

import argparse
import random
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tqdm import tqdm
from scipy.stats import spearmanr

import torch
import torchvision.transforms.functional as F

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


def auc_trapz(y, x):
    if hasattr(np, "trapezoid"):
        return float(np.trapezoid(y, x))
    return float(np.trapz(y, x))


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


def load_brisc_test_images(dataset_config, num_per_class=17, eval_class='all'):
    """Load test images balanced across classes or filtered by specific class.
    
    Args:
        dataset_config: Dataset configuration dict
        num_per_class: Number of images per class to sample
        eval_class: 'all', 'glioma', 'meningioma', 'pituitary', or 'no_tumor'
    """
    seg_path = Path(dataset_config['segmentation_path'])
    test_images_dir = seg_path / 'test' / 'images'
    
    all_classes = ['glioma', 'meningioma', 'pituitary', 'no_tumor']
    
    # Determine which classes to load based on eval_class
    if eval_class == 'all':
        target_classes = all_classes
    else:
        target_classes = [eval_class]
    
    image_list = []
    class_groups = {c: [] for c in target_classes}
    
    # Load tumor images
    for img_path in sorted(test_images_dir.glob('*.jpg')):
        fname = img_path.name
        for cls_name in ['glioma', 'meningioma', 'pituitary']:
            if cls_name in target_classes:
                code = cls_name[:2]
                if f"_{code}_" in fname:
                    class_groups[cls_name].append(str(img_path))
                    break
                    
    # Load no_tumor images if needed
    if 'no_tumor' in target_classes:
        base_dir = seg_path.parent
        class_test_dir = base_dir / 'classification_task' / 'test' / 'no_tumor'
        if class_test_dir.exists():
            for img_path in sorted(class_test_dir.glob('*.jpg')):
                class_groups['no_tumor'].append(str(img_path))
                
    # Sample balanced set
    final_images = []
    print(f"[INFO] Sampling ~{num_per_class} images per class (eval_class={eval_class}):")
    for cls in target_classes:
        avail = len(class_groups[cls])
        count = min(avail, num_per_class)
        sampled = random.sample(class_groups[cls], count)
        final_images.extend([(p, cls) for p in sampled])
        print(f"  - {cls}: {count}/{avail}")
        
    return final_images, target_classes

def load_and_prepare_image(image_path, transform, device):
    image = cv2.imread(image_path)
    if image is None: return None, None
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

# ============================================================================
# FAITHFULNESS
# ============================================================================
def compute_faithfulness(model, image_tensor, heatmap, pred_class, original_logit, 
                        num_iterations=200, grid_size=14):
    """
    Compute Faithfulness Correlation (Spearman).
    Perturbs patches and measures correlation between heatmap sum in patch and logit drop.
    """
    img_size = 224
    patch_size = img_size // grid_size
    num_patches = grid_size * grid_size
    
    # Prepare blur baseline
    blurred_tensor = F.gaussian_blur(image_tensor, kernel_size=(21, 21), sigma=(7.0, 7.0))
    
    attribution_sums = []
    logit_diffs = []
    
    # Stratified sampling of subset sizes
    subset_sizes = [0.1, 0.2, 0.3, 0.4, 0.5]
    iterations_per_size = num_iterations // len(subset_sizes)
    
    for size in subset_sizes:
        num_patches_to_perturb = int(num_patches * size)
        
        for _ in range(iterations_per_size):
            patch_indices = np.random.choice(num_patches, size=num_patches_to_perturb, replace=False)
            
            perturbed_tensor = image_tensor.clone()
            attr_sum = 0.0

            for idx in patch_indices:
                r = idx // grid_size
                c = idx % grid_size
                r_s, r_e = r * patch_size, (r + 1) * patch_size
                c_s, c_e = c * patch_size, (c + 1) * patch_size
                
                # Perturb
                perturbed_tensor[0, :, r_s:r_e, c_s:c_e] = blurred_tensor[0, :, r_s:r_e, c_s:c_e]
                
                # Sum attribution
                if r_e <= heatmap.shape[0] and c_e <= heatmap.shape[1]:
                    attr_sum += float(heatmap[r_s:r_e, c_s:c_e].sum())
            
            # Get perturbed logit
            with torch.no_grad():
                out = model(perturbed_tensor)
                pert_logit = out[0, pred_class].item()
                
            attribution_sums.append(attr_sum)
            logit_diffs.append(original_logit - pert_logit)
            
    # Compute Spearman correlation
    if np.std(attribution_sums) > 1e-6 and np.std(logit_diffs) > 1e-6:
        corr, _ = spearmanr(attribution_sums, logit_diffs)
        return corr
    return 0.0

# ============================================================================
# FIDELITY
# ============================================================================
def compute_fidelity(model, image_tensor, heatmap, pred_class, original_prob,
                    device, top_k_percentiles=[5, 10, 15, 20, 25, 30, 35, 40, 45, 50]):
    """
    Compute Score Fidelity (AUC) and Decision Fidelity (AUC).
    Uses Soft Masking + Blur Baseline.
    """
    blurred_tensor = F.gaussian_blur(image_tensor, kernel_size=(21, 21), sigma=(7.0, 7.0))
    
    score_fid_list = []
    decision_fid_list = []
    
    for percentile in top_k_percentiles:
        threshold = np.percentile(heatmap, 100 - percentile)
        mask = (heatmap >= threshold).astype(np.float32)
        
        # Soft Masking
        mask_t = torch.from_numpy(mask).unsqueeze(0).unsqueeze(0).to(device)
        soft_mask = F.gaussian_blur(mask_t, kernel_size=(11, 11), sigma=(1.5, 1.5))
        soft_mask = soft_mask.expand(1, 3, 224, 224)
        
        # Combine: Keep important (image), blur unimportant (baseline)
        # WAIT: The definition of Insertion/Deletion vs Fidelity can be confusing.
        # Score Fidelity (as per consistency with Brain Stroke script):
        # "How well top-k important pixels preserve the model's prediction probability."
        # So we keep TOP-K (image) and mask REST (blur).
        masked_tensor = image_tensor * soft_mask + blurred_tensor * (1.0 - soft_mask)
        
        with torch.no_grad():
            out = model(masked_tensor)
            probs = torch.softmax(out, dim=1).cpu().numpy()[0]
            masked_prob = probs[pred_class]
            masked_class = np.argmax(probs)
            
        # Score Fidelity: 1 - |Prob_orig - Prob_masked|
        # Ideally, if important pixels are kept, Prob_masked approx Prob_orig.
        score_fid = 1.0 - abs(original_prob - masked_prob)
        
        # Decision Fidelity: 1 if class preserved
        decision_fid = 1.0 if masked_class == pred_class else 0.0
        
        score_fid_list.append(score_fid)
        decision_fid_list.append(decision_fid)
        
    # Calculate AUC
    x = np.array(top_k_percentiles) / 100.0
    dx = x[-1] - x[0]
    score_auc = float(auc_trapz(score_fid_list, x) / dx) if dx > 0 else float(score_fid_list[0])
    decision_auc = float(auc_trapz(decision_fid_list, x) / dx) if dx > 0 else float(decision_fid_list[0])
    return score_auc, decision_auc

def plot_metrics_summary(results_df, output_dir):
    """Generate summary plots."""
    methods = results_df['method'].unique()
    metrics = ['faithfulness', 'score_fidelity', 'decision_fidelity']
    
    for metric in metrics:
        means = []
        stds = []
        for m in methods:
            subset = results_df[results_df['method'] == m]
            means.append(subset[metric].mean())
            stds.append(subset[metric].std())
            
        plt.figure(figsize=(10, 6))
        bars = plt.bar(methods, means, yerr=stds, capsize=10, 
                      color=['#3498db', '#e74c3c', '#2ecc71'], alpha=0.8)
        
        plt.title(f'{metric.replace("_", " ").title()} Comparison', fontsize=14)
        plt.ylabel('Score / AUC')
        plt.ylim(-0.1, 1.1)
        plt.grid(axis='y', linestyle='--', alpha=0.3)
        
        for bar, val in zip(bars, means):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height(), f'{val:.3f}', 
                    ha='center', va='bottom', fontweight='bold')
            
        plt.savefig(output_dir / f"{metric}_comparison.png", dpi=300)
        plt.close()


def write_detailed_summary(
    results_df: pd.DataFrame,
    output_dir: Path,
    dataset_name: str,
    split: str,
    eval_class: str,
    alpha: float,
    threshold: float,
    gamma: float,
):
    """Write detailed fidelity/faithfulness summary (aligned with BraTS/ISLES)."""
    summary_lines = []
    summary_lines.append("=" * 96)
    summary_lines.append("BRISC2025 Fidelity/Faithfulness Summary")
    summary_lines.append("=" * 96)
    summary_lines.append(f"Dataset    : {dataset_name}")
    summary_lines.append(f"Split      : {split}")
    summary_lines.append(f"Eval class : {eval_class}")
    summary_lines.append(f"Alpha      : {alpha}")
    summary_lines.append(f"Threshold  : {threshold}")
    summary_lines.append(f"Gamma      : {gamma}")
    summary_lines.append("-" * 96)

    grouped = results_df.groupby("method")[["faithfulness", "score_fidelity", "decision_fidelity"]].agg(
        ["mean", "std"]
    )
    for method in ["gradcam", "shap", "sham"]:
        if method not in grouped.index:
            continue
        row = grouped.loc[method]
        summary_lines.append(
            f"{method.upper():<8} | "
            f"Faith={row[('faithfulness', 'mean')]:.4f} +- {row[('faithfulness', 'std')]:.4f} | "
            f"ScoreFid={row[('score_fidelity', 'mean')]:.4f} +- {row[('score_fidelity', 'std')]:.4f} | "
            f"DecFid={row[('decision_fidelity', 'mean')]:.4f} +- {row[('decision_fidelity', 'std')]:.4f}"
        )

    summary_lines.append("-" * 96)
    summary_lines.append("By GT label")
    if "gt_label" in results_df.columns:
        grouped_gt = (
            results_df.groupby(["gt_label", "method"])[["faithfulness", "score_fidelity", "decision_fidelity"]]
            .agg(["mean", "std"])
            .reset_index()
        )
        for gt in sorted(grouped_gt["gt_label"].unique()):
            summary_lines.append(f"  gt_label={gt}")
            sub = grouped_gt[grouped_gt["gt_label"] == gt]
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
    with open(output_dir / "fidelity_faithfulness_final_summary.txt", "w") as f:
        f.write("\n".join(summary_lines))


def main():
    parser = argparse.ArgumentParser(description="BRISC2025 Faithfulness and Fidelity")
    parser.add_argument("--model_config", default="configs/model.yaml")
    parser.add_argument("--dataset_config", default="configs/datasets/brisc2025.yaml")
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--alpha", type=float, default=0.70, help="Frozen default from optimization")
    parser.add_argument("--threshold", type=float, default=0.3, help="Frozen threshold metadata from optimization")
    parser.add_argument("--gamma", type=float, default=0.9)
    parser.add_argument("--num_images", type=int, default=70)
    parser.add_argument("--num_samples", type=int, default=None, help="Alias for --num_images")
    parser.add_argument(
        "--eval_class",
        type=str,
        default="all",
        choices=["all", "glioma", "meningioma", "pituitary", "no_tumor"],
        help="GT class pool to evaluate. Explanations are generated for model predictions.",
    )
    parser.add_argument("--num_background", type=int, default=10, help="Number of train images for SHAP background")
    parser.add_argument("--output_dir", default="results/brisc2025/fidelity_faithfulness")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    effective_num = args.num_samples if args.num_samples is not None else args.num_images
    
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    dataset_cfg = load_config(args.dataset_config)
    model_cfg = load_config(args.model_config)
    if dataset_cfg["name"] != "brisc2025":
        raise ValueError(f"This script only supports brisc2025, got {dataset_cfg['name']}")

    print(f"[INFO] Loading model on {device}...")
    model = load_model(
        model_name=model_cfg["model_name"],
        num_classes=dataset_cfg["num_classes"],
        weights_path=model_cfg["weights"]["brisc2025_best"],
        device=str(device),
    )
    target_layer = get_target_layer(model, model_cfg["model_name"])

    # Load Data
    if args.eval_class == "all":
        num_per_class = effective_num // 4 + 1
    else:
        num_per_class = effective_num
    images, classes = load_brisc_test_images(dataset_cfg, num_per_class=num_per_class, eval_class=args.eval_class)

    # Setup Explainer - use train split for SHAP background (no data leakage)
    print("[INFO] Initializing SHAP explainer...")
    bg_paths = collect_brisc_train_background_images(
        dataset_cfg,
        num_background=args.num_background,
        seed=args.seed,
    )
    transform = get_default_transforms()
    bg_tensors = []
    for p in bg_paths:
        _, t = load_and_prepare_image(p, transform, device)
        if t is not None:
            bg_tensors.append(t)
    if not bg_tensors:
        raise RuntimeError("No valid train background images were loaded for SHAP explainer.")
    background_data = torch.cat(bg_tensors, dim=0)
    shap_explainer = create_sham_explainer(model, background_data, device)
    
    results = []
    methods = ["gradcam", "shap", "sham"]
    class_names = ["glioma", "meningioma", "pituitary", "no_tumor"]
    class_to_idx = {c: i for i, c in enumerate(class_names)}

    print(f"\n[INFO] Starting evaluation on {len(images)} images...")

    for img_path, cls_name in tqdm(images, desc="Fidelity/Faithfulness"):
        _, img_tensor = load_and_prepare_image(img_path, transform, device)
        if img_tensor is None:
            continue

        pred_idx, pred_prob, pred_logit = get_model_prediction(model, img_tensor)

        try:
            gc_hm, shap_hm = calculate_raw_heatmaps(
                model, shap_explainer, img_tensor, pred_idx, target_layer, device
            )
            sham_hm = calculate_sham(gc_hm, shap_hm, alpha=args.alpha, gamma=args.gamma)
            
            heatmaps = {
                'gradcam': normalize_heatmap(gc_hm),
                'shap': normalize_heatmap(shap_hm),
                'sham': sham_hm
            }
            
            for m in methods:
                hm = heatmaps[m]
                
                # Faithfulness
                faith = compute_faithfulness(model, img_tensor, hm, pred_idx, pred_logit)
                
                # Fidelity
                d_hm = hm.copy()
                if m == 'sham': # Denoise SHAM for evaluation stability (relative threshold)
                    d_hm[d_hm < 0.1 * d_hm.max()] = 0
                score_fid, dec_fid = compute_fidelity(model, img_tensor, d_hm, pred_idx, pred_prob, device)
                
                results.append(
                    {
                        "image": Path(img_path).name,
                        "method": m,
                        "gt_label": class_to_idx[cls_name],
                        "gt_class": cls_name,
                        "pred_class": pred_idx,
                        "pred_prob": pred_prob,
                        "pred_logit": pred_logit,
                        "faithfulness": faith,
                        "score_fidelity": score_fid,
                        "decision_fidelity": dec_fid,
                    }
                )
                
        except Exception as e:
            print(f"Error processing {img_path}: {e}")
            continue
            
    if not results:
        raise RuntimeError("No fidelity results generated.")

    df = pd.DataFrame(results)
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
            "eval_class": args.eval_class,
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
        eval_class=args.eval_class,
        alpha=args.alpha,
        threshold=args.threshold,
        gamma=args.gamma,
    )
    plot_metrics_summary(df, output_dir)
    print(summary)
    print(f"[INFO] Results saved to {output_dir}")

if __name__ == "__main__":
    main()
