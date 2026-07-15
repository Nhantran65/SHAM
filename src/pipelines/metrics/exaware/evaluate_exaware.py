"""
Driver: compute explainability-aware metrics (Ex-Precision/Recall/F1) for one dataset.

Usage:
    python -m src.pipelines.metrics.exaware.evaluate_exaware --dataset brain_stroke --device cuda:0
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.pipelines.metrics.exaware.adapters import get_adapter
from src.pipelines.metrics.exaware.exaware_core import run_eval, compute_metrics, save_results


def parse_args():
    p = argparse.ArgumentParser(description="Explainability-aware metrics (per-dataset).")
    p.add_argument("--dataset", required=True,
                   choices=["brain_stroke", "brats2020", "isles2022", "brisc2025"])
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n_per_class", type=int, default=63)
    p.add_argument("--n_background", type=int, default=16)
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    adapter = get_adapter(args.dataset)
    print(f"[INFO] {adapter.name}: alpha*={adapter.alpha} (src={adapter.alpha_src}), "
          f"tau={adapter.tau} (src={adapter.tau_src}), gamma={adapter.gamma}")

    rows = run_eval(adapter, device, args.seed, args.n_per_class, args.n_background)
    metrics = compute_metrics(adapter, rows)
    summary_path = save_results(adapter, rows, metrics, args.seed, args.n_per_class, args.n_background)

    print("\n" + "=" * 56)
    print(f"Explainability-Aware Metrics — {adapter.name}")
    print("=" * 56)
    for name, m in metrics["per_class"].items():
        print(f"[{name}] TP_cls={m['TP_cls']} FP={m['FP']} FN={m['FN']} "
              f"theo_ref={m['theoretical_best']:.4f} n_clipped={m['n_clipped']}")
        print(f"         raw : Ex-P={m['ex_precision']:.4f}  Ex-R={m['ex_recall']:.4f}  Ex-F1={m['ex_f1']:.4f}  meanIoU_TP={m['mean_iou_TP']:.4f}")
        print(f"         norm: Ex-P={m['ex_precision_norm']:.4f}  Ex-R={m['ex_recall_norm']:.4f}  Ex-F1={m['ex_f1_norm']:.4f}  mean_nIoU_TP={m['mean_niou_TP']:.4f}")
    if len(metrics["per_class"]) > 1:
        mac = metrics["macro"]
        print(f"[MACRO raw ] Ex-P={mac['ex_precision']:.4f}  Ex-R={mac['ex_recall']:.4f}  Ex-F1={mac['ex_f1']:.4f}")
        print(f"[MACRO norm] Ex-P={mac['ex_precision_norm']:.4f}  Ex-R={mac['ex_recall_norm']:.4f}  Ex-F1={mac['ex_f1_norm']:.4f}")
    print("=" * 56)
    print(f"[INFO] Saved: {summary_path}")


if __name__ == "__main__":
    main()
