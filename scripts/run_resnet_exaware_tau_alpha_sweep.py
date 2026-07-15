#!/usr/bin/env python3
"""Run TP-gated tau/alpha sweep for ResNet101 ex-aware IoU.

This mirrors the ConvNeXt debug sweep protocol:
  - fixed evaluation subset, n_per_class=63
  - TP-gated positive rows only
  - TP-row scalar normalized mean IoU
  - alpha grid 0.0..1.0
  - tau grid supplied by CLI

Outputs are written under:
  results/resnet101_tp_gated_tau_alpha_sweep_<tag>/
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core.sham import calculate_gradcam, calculate_sham, create_sham_explainer
from src.metrics.iou import calculate_iou
from src.pipelines.metrics.exaware.adapters import get_adapter
from src.pipelines.metrics.exaware.alpha_sweep_exaware import ALPHAS, _calculate_shap_fast
from src.pipelines.metrics.exaware.exaware_core import theoretical_best_iou
from src.utils.io_utils import load_config

DATASETS = ["brain_stroke", "brats2020", "brisc2025", "isles2022"]
EPS = 1e-8


def _read_resnet_alpha(dataset: str) -> tuple[float | None, str | None]:
    path = PROJECT_ROOT / "results" / dataset / "resnet101" / "sham_optimization" / "optimization_results.json"
    if not path.exists():
        return None, None
    with open(path) as f:
        data = json.load(f)
    return float(data.get("optimal_alpha")), str(path.relative_to(PROJECT_ROOT))


def _init_state(adapter, taus: list[float]):
    return {
        tau: {
            cls_id: {
                "name": adapter.class_names[cls_id],
                "tp_count": 0,
                "theoretical_sum": 0.0,
                "iou_sum_by_alpha": {a: 0.0 for a in ALPHAS},
            }
            for cls_id in adapter.positive_classes
        }
        for tau in taus
    }


def _summarize(adapter, state, taus: list[float]) -> dict:
    per_tau = {}
    for tau in taus:
        per_alpha = {}
        per_class = {}
        for cls_id, cls_state in state[tau].items():
            cls_name = cls_state["name"]
            tp_count = cls_state["tp_count"]
            theo_mean = cls_state["theoretical_sum"] / tp_count if tp_count else 0.0
            per_class[cls_name] = {
                "tp_count": tp_count,
                "theoretical_best_TP": round(theo_mean, 6),
                "alpha_results": {},
            }
            for alpha in ALPHAS:
                raw_mean = cls_state["iou_sum_by_alpha"][alpha] / tp_count if tp_count else 0.0
                norm_mean = raw_mean / max(theo_mean, EPS)
                per_class[cls_name]["alpha_results"][f"{alpha:.1f}"] = {
                    "mean_iou_raw_TP": round(raw_mean, 6),
                    "mean_iou_norm_TP": round(norm_mean, 6),
                }

        for alpha in ALPHAS:
            norm_vals = [
                cls_data["alpha_results"][f"{alpha:.1f}"]["mean_iou_norm_TP"]
                for cls_data in per_class.values()
            ]
            raw_vals = [
                cls_data["alpha_results"][f"{alpha:.1f}"]["mean_iou_raw_TP"]
                for cls_data in per_class.values()
            ]
            per_alpha[f"{alpha:.1f}"] = {
                "mean_iou_norm_TP": round(float(np.mean(norm_vals)), 6) if norm_vals else 0.0,
                "mean_iou_raw_TP": round(float(np.mean(raw_vals)), 6) if raw_vals else 0.0,
            }

        best_alpha = max(ALPHAS, key=lambda a: per_alpha[f"{a:.1f}"]["mean_iou_norm_TP"])
        per_tau[f"{tau:.2f}"] = {
            "best_alpha": best_alpha,
            "best_mean_iou_norm_TP": per_alpha[f"{best_alpha:.1f}"]["mean_iou_norm_TP"],
            "best_mean_iou_raw_TP": per_alpha[f"{best_alpha:.1f}"]["mean_iou_raw_TP"],
            "alpha_results": per_alpha,
            "per_class": per_class,
        }

    best_tau_key = max(per_tau, key=lambda t: per_tau[t]["best_mean_iou_norm_TP"])
    return {
        "model": "resnet101",
        "metric": "TP-row scalar normalized mean IoU",
        "alphas": ALPHAS,
        "taus": taus,
        "best_tau": float(best_tau_key),
        "best_alpha": per_tau[best_tau_key]["best_alpha"],
        "best_mean_iou_norm_TP": per_tau[best_tau_key]["best_mean_iou_norm_TP"],
        "best_mean_iou_raw_TP": per_tau[best_tau_key]["best_mean_iou_raw_TP"],
        "tau_results": per_tau,
    }


def _write_outputs(dataset: str, summary: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "tau_alpha_sweep_results.json", "w") as f:
        json.dump(summary, f, indent=2)

    with open(out_dir / "tau_alpha_sweep_best_by_tau.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["tau", "best_alpha", "best_mean_iou_norm_TP", "best_mean_iou_raw_TP"])
        for tau_key, tau_data in summary["tau_results"].items():
            writer.writerow([
                tau_key,
                f"{tau_data['best_alpha']:.1f}",
                f"{tau_data['best_mean_iou_norm_TP']:.6f}",
                f"{tau_data['best_mean_iou_raw_TP']:.6f}",
            ])

    with open(out_dir / "tau_alpha_grid_norm.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["tau"] + [f"{a:.1f}" for a in ALPHAS])
        for tau_key, tau_data in summary["tau_results"].items():
            writer.writerow([
                tau_key,
                *[
                    f"{tau_data['alpha_results'][f'{a:.1f}']['mean_iou_norm_TP']:.6f}"
                    for a in ALPHAS
                ],
            ])

    fig, ax = plt.subplots(figsize=(10, 6))
    for tau_key, tau_data in summary["tau_results"].items():
        ys = [tau_data["alpha_results"][f"{a:.1f}"]["mean_iou_norm_TP"] for a in ALPHAS]
        ax.plot(ALPHAS, ys, marker="o", linewidth=1.5, label=f"tau={tau_key}")
    ax.set_title(f"ResNet101 TP-gated tau/alpha sweep - {dataset}", fontweight="bold")
    ax.set_xlabel("Alpha (alpha)")
    ax.set_ylabel("TP-row normalized mean IoU")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "tau_alpha_sweep_plot.png", dpi=250, bbox_inches="tight")
    plt.close(fig)


def run_dataset(args, dataset: str, out_root: Path) -> dict:
    adapter = get_adapter(dataset)
    adapter.model_cfg = load_config(str(PROJECT_ROOT / args.model_config))
    adapter.alpha, adapter.alpha_src = _read_resnet_alpha(dataset)

    transform = adapter.make_transform()
    model, target_layer = adapter.load_model_and_layer(args.device)
    bg = adapter.build_background(args.n_background, args.background_seed, transform).to(args.device)
    explainer = create_sham_explainer(model, bg, args.device)
    subset = adapter.collect_subset(args.seed, args.n_per_class, split=args.split)
    state = _init_state(adapter, args.taus)

    num_pos = 0
    num_tp = 0
    skipped = 0

    for rec in tqdm(subset, desc=f"{dataset} resnet tau/alpha"):
        if not rec.needs_iou:
            continue
        num_pos += 1
        img_rgb = adapter.load_image_rgb(rec)
        mask = adapter.load_mask(rec)
        if img_rgb is None or mask is None:
            skipped += 1
            continue

        x = transform(img_rgb).unsqueeze(0).to(args.device)
        with torch.no_grad():
            raw_pred = int(torch.argmax(model(x), dim=1).item())
        y_pred_eval = adapter.collapse(raw_pred)
        if y_pred_eval != rec.y_true:
            continue

        num_tp += 1
        h_gc = calculate_gradcam(model, x, raw_pred, target_layer, args.device)
        h_s, shap_ok = _calculate_shap_fast(explainer, x, raw_pred, args.device, args.shap_nsamples)
        if not shap_ok:
            h_s = np.zeros_like(h_gc)

        h_by_alpha = {
            alpha: calculate_sham(
                h_gc,
                h_s,
                alpha=alpha,
                gamma=adapter.gamma,
                denoise_threshold=0.0,
            )
            for alpha in ALPHAS
        }

        for tau in args.taus:
            cls_state = state[tau][rec.y_true]
            cls_state["tp_count"] += 1
            cls_state["theoretical_sum"] += theoretical_best_iou(mask, tau)
            for alpha, h in h_by_alpha.items():
                cls_state["iou_sum_by_alpha"][alpha] += float(calculate_iou(h, mask, threshold=tau))

    summary = _summarize(adapter, state, args.taus)
    summary["dataset"] = dataset
    summary["config"] = {
        "model_config": args.model_config,
        "alpha_src_old_resnet": adapter.alpha_src,
        "seed": args.seed,
        "background_seed": args.background_seed,
        "n_per_class": args.n_per_class,
        "n_background": args.n_background,
        "shap_nsamples": args.shap_nsamples,
        "split": args.split,
        "selection": "tp",
        "num_eval_images": len(subset),
        "num_positive_images": num_pos,
        "num_tp_images": num_tp,
        "skipped": skipped,
    }
    _write_outputs(dataset, summary, out_root / dataset)
    return summary


def parse_args():
    parser = argparse.ArgumentParser(description="ResNet101 TP-gated tau/alpha sweep.")
    parser.add_argument("--dataset", choices=DATASETS)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--model_config", default="configs/model_resnet101.yaml")
    parser.add_argument("--split", default="test", choices=["test", "val"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--background_seed", type=int, default=42)
    parser.add_argument("--n_per_class", type=int, default=63)
    parser.add_argument("--n_background", type=int, default=16)
    parser.add_argument("--shap_nsamples", type=int, default=20)
    parser.add_argument("--taus", type=float, nargs="+", default=[0.10, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60])
    parser.add_argument("--output_tag", default="20260705")
    return parser.parse_args()


def main():
    args = parse_args()
    args.device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    targets = DATASETS if args.all else [args.dataset]
    if not targets or targets == [None]:
        raise SystemExit("Pass --dataset <name> or --all.")

    out_root = PROJECT_ROOT / "results" / f"resnet101_tp_gated_tau_alpha_sweep_{args.output_tag}"
    out_root.mkdir(parents=True, exist_ok=True)

    summaries = []
    for dataset in targets:
        summaries.append(run_dataset(args, dataset, out_root))

    with open(out_root / "summary.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["dataset", "best_tau", "best_alpha", "best_mean_iou_norm_TP", "best_mean_iou_raw_TP", "num_positive_images", "num_tp_images"])
        for s in summaries:
            writer.writerow([
                s["dataset"],
                f"{s['best_tau']:.2f}",
                f"{s['best_alpha']:.1f}",
                f"{s['best_mean_iou_norm_TP']:.6f}",
                f"{s['best_mean_iou_raw_TP']:.6f}",
                s["config"]["num_positive_images"],
                s["config"]["num_tp_images"],
            ])

    with open(out_root / "summary.md", "w") as f:
        f.write("# ResNet101 TP-gated tau/alpha sweep\n\n")
        f.write("| Dataset | Best tau | Best alpha | Best TP-row norm IoU | Raw IoU at best | Positive | TP |\n")
        f.write("|---|---:|---:|---:|---:|---:|---:|\n")
        for s in summaries:
            f.write(
                f"| {s['dataset']} | {s['best_tau']:.2f} | {s['best_alpha']:.1f} | "
                f"{s['best_mean_iou_norm_TP']:.4f} | {s['best_mean_iou_raw_TP']:.4f} | "
                f"{s['config']['num_positive_images']} | {s['config']['num_tp_images']} |\n"
            )

    print(out_root)
    for s in summaries:
        print(
            f"{s['dataset']}: tau={s['best_tau']:.2f}, alpha={s['best_alpha']:.1f}, "
            f"norm={s['best_mean_iou_norm_TP']:.4f}, raw={s['best_mean_iou_raw_TP']:.4f}, "
            f"TP={s['config']['num_tp_images']}/{s['config']['num_positive_images']}"
        )


if __name__ == "__main__":
    main()
