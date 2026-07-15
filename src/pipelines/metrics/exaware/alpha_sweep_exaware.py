"""
Run SHAM alpha sweep on the explainability-aware evaluation subset.

This creates new alpha curves using the final TP-row scalar normalized IoU:
    score(alpha) = mean_TP IoU(alpha) / mean_TP theoretical_i

Predictions are computed once; Grad-CAM and SHAP are computed once per TP row;
then SHAM is evaluated for every alpha.

Usage:
    python -m src.pipelines.metrics.exaware.alpha_sweep_exaware --dataset brain_stroke
    python -m src.pipelines.metrics.exaware.alpha_sweep_exaware --all
    python -m src.pipelines.metrics.exaware.alpha_sweep_exaware --all --shap_nsamples 20
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core.sham import calculate_gradcam, calculate_sham, create_sham_explainer
from src.metrics.iou import calculate_iou
from src.pipelines.metrics.exaware.adapters import get_adapter
from src.pipelines.metrics.exaware.exaware_core import theoretical_best_iou

DATASETS = ["brain_stroke", "brats2020", "isles2022", "brisc2025"]
ALPHAS = [round(x / 10, 1) for x in range(11)]
EPS = 1e-8


def _extract_shap_heatmap(shap_values, class_idx: int) -> np.ndarray:
    if isinstance(shap_values, list):
        if class_idx >= len(shap_values):
            print(f"  [ERROR] SHAP returned {len(shap_values)} classes; requested {class_idx}")
            return np.zeros((224, 224), dtype=np.float32)
        shap_for_class = shap_values[class_idx][0]
        if shap_for_class.ndim == 3:
            if shap_for_class.shape[0] in (1, 3):
                return np.mean(shap_for_class, axis=0).astype(np.float32)
            return np.mean(shap_for_class, axis=2).astype(np.float32)
        return shap_for_class.astype(np.float32)

    if shap_values.ndim == 5:
        if class_idx >= shap_values.shape[4]:
            print(f"  [ERROR] SHAP shape {shap_values.shape}; requested class {class_idx}")
            return np.zeros((224, 224), dtype=np.float32)
        return np.mean(shap_values[0, :, :, :, class_idx], axis=0).astype(np.float32)

    if len(shap_values.shape) >= 2 and class_idx >= shap_values.shape[1]:
        print(f"  [ERROR] SHAP shape {shap_values.shape}; requested class {class_idx}")
        return np.zeros((224, 224), dtype=np.float32)
    shap_for_class = shap_values[0, class_idx]
    if shap_for_class.ndim == 3:
        return np.mean(shap_for_class, axis=2).astype(np.float32)
    return shap_for_class.astype(np.float32)


def _calculate_shap_fast(explainer, img_tensor, target_class: int, device, nsamples: int):
    try:
        with torch.enable_grad():
            inp = img_tensor.clone().detach().requires_grad_(True).to(device)
            shap_values = (
                explainer.shap_values(inp, nsamples=nsamples)
                if nsamples and nsamples > 0
                else explainer.shap_values(inp)
            )
        h = _extract_shap_heatmap(shap_values, target_class)
        return h, np.abs(h).max() > 1e-8
    except Exception as e:
        print(f"  [WARN] SHAP GPU fail: {e}")

    try:
        with torch.enable_grad():
            inp = img_tensor.cpu().clone().detach().requires_grad_(True)
            shap_values = (
                explainer.shap_values(inp, nsamples=nsamples)
                if nsamples and nsamples > 0
                else explainer.shap_values(inp)
            )
        h = _extract_shap_heatmap(shap_values, target_class)
        return h, np.abs(h).max() > 1e-8
    except Exception as e:
        print(f"  [ERROR] SHAP CPU fallback failed: {e}")
        return np.zeros((224, 224), dtype=np.float32), False


def _empty_class_state(adapter):
    return {
        cls_id: {
            "name": adapter.class_names[cls_id],
            "tp_count": 0,
            "theoretical_sum": 0.0,
            "iou_sum_by_alpha": {a: 0.0 for a in ALPHAS},
        }
        for cls_id in adapter.positive_classes
    }


def _summarize(adapter, class_state, shap_nsamples: int):
    per_alpha = {}
    per_class = {}

    for cls_id, state in class_state.items():
        cls_name = state["name"]
        tp_count = state["tp_count"]
        theo_mean = state["theoretical_sum"] / tp_count if tp_count else 0.0
        per_class[cls_name] = {
            "tp_count": tp_count,
            "theoretical_best_TP": round(theo_mean, 6),
            "alpha_results": {},
        }
        for alpha in ALPHAS:
            raw_mean = state["iou_sum_by_alpha"][alpha] / tp_count if tp_count else 0.0
            norm_mean = raw_mean / max(theo_mean, EPS)
            per_class[cls_name]["alpha_results"][f"{alpha:.1f}"] = {
                "mean_iou_raw_TP": round(raw_mean, 6),
                "mean_iou_norm_TP": round(norm_mean, 6),
            }

    for alpha in ALPHAS:
        norm_vals = [
            per_class[state["name"]]["alpha_results"][f"{alpha:.1f}"]["mean_iou_norm_TP"]
            for state in class_state.values()
        ]
        raw_vals = [
            per_class[state["name"]]["alpha_results"][f"{alpha:.1f}"]["mean_iou_raw_TP"]
            for state in class_state.values()
        ]
        per_alpha[f"{alpha:.1f}"] = {
            "mean_iou_raw_TP": round(float(np.mean(raw_vals)), 6),
            "mean_iou_norm_TP": round(float(np.mean(norm_vals)), 6),
        }

    best_alpha = max(ALPHAS, key=lambda a: per_alpha[f"{a:.1f}"]["mean_iou_norm_TP"])
    return {
        "dataset": adapter.name,
        "model": adapter.model_cfg["model_name"],
        "metric": "TP-row scalar normalized mean IoU",
        "alphas": ALPHAS,
        "optimal_alpha_on_subset": best_alpha,
        "best_mean_iou_norm_TP": per_alpha[f"{best_alpha:.1f}"]["mean_iou_norm_TP"],
        "alpha_results": per_alpha,
        "per_class": per_class,
        "config": {
            "tau": adapter.tau,
            "tau_src": adapter.tau_src,
            "gamma": adapter.gamma,
            "shap_nsamples": shap_nsamples,
            "n_per_class": None,
            "n_background": None,
            "seed": None,
            "split": None,
            "selection": None,
            "normalization": "TP-row scalar",
        },
    }


def _write_csv(summary, out_dir: Path):
    path = out_dir / "alpha_sweep_results.csv"
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["alpha", "mean_iou_raw_TP", "mean_iou_norm_TP"],
        )
        writer.writeheader()
        for alpha in ALPHAS:
            row = summary["alpha_results"][f"{alpha:.1f}"]
            writer.writerow({
                "alpha": f"{alpha:.1f}",
                "mean_iou_raw_TP": f"{row['mean_iou_raw_TP']:.6f}",
                "mean_iou_norm_TP": f"{row['mean_iou_norm_TP']:.6f}",
            })
    return path


def _plot(summary, out_dir: Path):
    alphas = ALPHAS
    scores = [summary["alpha_results"][f"{a:.1f}"]["mean_iou_norm_TP"] for a in alphas]
    best_alpha = summary["optimal_alpha_on_subset"]
    best_score = summary["best_mean_iou_norm_TP"]

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(alphas, scores, "b-o", linewidth=2, markersize=8, label="Normalized Mean IoU")
    for x, y in zip(alphas, scores):
        ax.annotate(
            f"{y:.4f}",
            xy=(x, y),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
            color="black",
            alpha=0.9,
        )

    ax.plot(best_alpha, best_score, "r*", markersize=20, label=f"Optimal α={best_alpha:.2f}")
    ax.axvline(x=0.0, color="green", linestyle="--", alpha=0.5, label="Pure SHAP")
    ax.axvline(x=1.0, color="orange", linestyle="--", alpha=0.5, label="Pure Grad-CAM")

    ax.set_xlabel("Alpha (α)", fontsize=12, fontweight="bold")
    ax.set_ylabel("Normalized Mean IoU Score", fontsize=12, fontweight="bold")
    ax.set_title(f"SHAM Alpha Optimization - {summary['dataset']}", fontsize=14, fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=10)
    ax.set_xlim(-0.05, 1.05)

    plt.tight_layout()
    out_path = out_dir / "optimization_plot.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    return out_path


def run_dataset(
    name: str,
    device,
    seed: int,
    n_per_class: int,
    n_background: int,
    shap_nsamples: int,
    background_seed: int | None = None,
    output_tag: str | None = None,
    tau_override: float | None = None,
    split: str = "test",
    selection: str = "tp",
):
    adapter = get_adapter(name)
    if tau_override is not None:
        adapter.tau = float(tau_override)
        adapter.tau_src = f"CLI override --tau_override={tau_override}"
    transform = adapter.make_transform()
    model, target_layer = adapter.load_model_and_layer(device)
    bg_seed = seed if background_seed is None else background_seed
    bg = adapter.build_background(n_background, bg_seed, transform).to(device)
    explainer = create_sham_explainer(model, bg, device)
    subset = adapter.collect_subset(seed, n_per_class, split=split)

    class_state = _empty_class_state(adapter)
    num_tp = 0
    num_pos = 0

    for rec in tqdm(subset, desc=f"{adapter.name} alpha sweep"):
        img_rgb = adapter.load_image_rgb(rec)
        if img_rgb is None:
            print(f"  [WARN] cannot read image {rec.image_path}; skip.")
            continue

        x = transform(img_rgb).unsqueeze(0).to(device)
        with torch.no_grad():
            raw_pred = int(torch.argmax(model(x), dim=1).item())
        y_pred_eval = adapter.collapse(raw_pred)

        if not rec.needs_iou:
            continue

        num_pos += 1
        mask = adapter.load_mask(rec)
        if mask is None:
            print(f"  [WARN] missing mask for positive {rec.image_id}; skip IoU.")
            continue

        if selection == "tp" and y_pred_eval != rec.y_true:
            continue

        num_tp += 1
        state = class_state[rec.y_true]
        state["tp_count"] += 1
        state["theoretical_sum"] += theoretical_best_iou(mask, adapter.tau)

        h_gc = calculate_gradcam(model, x, raw_pred, target_layer, device)
        h_s, shap_ok = _calculate_shap_fast(explainer, x, raw_pred, device, shap_nsamples)
        if not shap_ok:
            print(f"  [WARN] SHAP unavailable for {rec.image_id}; using Grad-CAM branch for all alphas.")
            h_s = np.zeros_like(h_gc)

        for alpha in ALPHAS:
            h_sham = calculate_sham(
                h_gc,
                h_s,
                alpha=alpha,
                gamma=adapter.gamma,
                denoise_threshold=0.0,
            )
            iou = float(calculate_iou(h_sham, mask, threshold=adapter.tau))
            state["iou_sum_by_alpha"][alpha] += iou

    summary = _summarize(adapter, class_state, shap_nsamples)
    summary["config"].update({
        "n_per_class": n_per_class,
        "n_background": n_background,
        "seed": seed,
        "background_seed": bg_seed,
        "split": split,
        "selection": selection,
        "num_eval_images": len(subset),
        "num_positive_images": num_pos,
        "num_tp_images": num_tp,
    })

    default_name = "exaware_alpha_sweep" if split == "test" else f"exaware_alpha_sweep_{split}"
    out_name = default_name if not output_tag else f"exaware_alpha_sweep_{output_tag}"
    out_dir = PROJECT_ROOT / "results" / adapter.dataset_dir / out_name
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "alpha_sweep_results.json", "w") as f:
        json.dump(summary, f, indent=2)
    _write_csv(summary, out_dir)
    plot_path = _plot(summary, out_dir)

    docs_dir = PROJECT_ROOT / "docs" / "figures"
    docs_dir.mkdir(parents=True, exist_ok=True)
    docs_name = (
        f"exaware_alpha_sweep_{adapter.dataset_dir}.png"
        if not output_tag
        else f"exaware_alpha_sweep_{adapter.dataset_dir}_{output_tag}.png"
    )
    if split != "test" and not output_tag:
        docs_name = f"exaware_alpha_sweep_{adapter.dataset_dir}_{split}.png"
    docs_plot = docs_dir / docs_name
    shutil.copyfile(plot_path, docs_plot)

    print(f"[INFO] {adapter.name}: best alpha on subset = {summary['optimal_alpha_on_subset']:.1f}, "
          f"score = {summary['best_mean_iou_norm_TP']:.4f}")
    print(f"[INFO] Saved: {plot_path}")
    print(f"[INFO] Copied: {docs_plot}")


def parse_args():
    parser = argparse.ArgumentParser(description="Ex-aware alpha sweep on fixed subset.")
    parser.add_argument("--dataset", choices=DATASETS)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument("--selection", choices=["tp", "all_positive"], default="tp",
                        help="Rows used for IoU credit: true positives only or all positive rows.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n_per_class", type=int, default=63)
    parser.add_argument("--n_background", type=int, default=16)
    parser.add_argument("--shap_nsamples", type=int, default=20,
                        help="SHAP samples for alpha sweep. Use 0 for SHAP default.")
    parser.add_argument("--background_seed", type=int,
                        help="Seed for TRAIN SHAP background. Defaults to --seed.")
    parser.add_argument("--output_tag",
                        help="Optional suffix for result/figure folders, e.g. seed7_bg42.")
    parser.add_argument("--tau_override", type=float,
                        help="Override the adapter IoU threshold for sensitivity checks.")
    return parser.parse_args()


def main():
    args = parse_args()
    targets = DATASETS if args.all else [args.dataset]
    if not targets or targets == [None]:
        raise SystemExit("Pass --dataset <name> or --all.")
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    for name in targets:
        run_dataset(
            name,
            device,
            args.seed,
            args.n_per_class,
            args.n_background,
            args.shap_nsamples,
            args.background_seed,
            args.output_tag,
            args.tau_override,
            args.split,
            args.selection,
        )


if __name__ == "__main__":
    main()
