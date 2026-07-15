"""
Retrofit normalized Ex-metrics onto EXISTING per_image.csv without re-running the
model/SHAP. Preserves the already-validated raw IoU values; only recomputes the
per-image 7x7-CAM theoretical ceiling (mask-only, no GPU) and rewrites
per_image.csv (adds iou_theoretical) and summary.json (adds normalized metrics).

Usage:
    python -m src.pipelines.metrics.exaware.renormalize_from_csv --dataset brain_stroke
    python -m src.pipelines.metrics.exaware.renormalize_from_csv --all
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.pipelines.metrics.exaware.adapters import get_adapter
from src.pipelines.metrics.exaware.exaware_core import (
    Row, theoretical_best_iou, compute_metrics, save_results)

DATASETS = ["brain_stroke", "brats2020", "isles2022", "brisc2025"]


def retrofit(name: str):
    adapter = get_adapter(name)
    out_dir = PROJECT_ROOT / "results" / adapter.dataset_dir / "exaware_metrics"
    csv_path = out_dir / "per_image.csv"
    summary_path = out_dir / "summary.json"
    if not csv_path.exists():
        print(f"[WARN] {csv_path} missing; skip {name}.")
        return

    cfg = json.load(open(summary_path))["config"]
    seed, n_per_class, n_bg = cfg["seed"], cfg["n_per_class"], cfg["n_background"]

    # rebuild the exact subset (deterministic) to recover mask paths by image_id
    id2rec = {r.image_id: r for r in adapter.collect_subset(seed, n_per_class)}

    pos_classes = set(adapter.positive_classes)
    rows: list[Row] = []
    n_pos, n_matched = 0, 0
    for d in csv.DictReader(open(csv_path)):
        is_tp = d["is_tp_eval"] == "1"
        y_true = int(d["y_true"])
        raw = float(d["iou_sham"]) if d["iou_sham"] != "" else None
        theo = None
        if y_true in pos_classes:   # every positive (TP and FN) needs a theoretical ceiling
            n_pos += 1
            rec = id2rec.get(d["image_id"])
            if rec is None:
                print(f"  [WARN] {d['image_id']} not reproduced by collect_subset; theoretical=NaN.")
            else:
                mask = adapter.load_mask(rec)
                if mask is not None:
                    n_matched += 1
                    theo = theoretical_best_iou(mask, adapter.tau)
        rows.append(Row(d["image_id"], y_true, int(d["raw_pred_class"]),
                        int(d["y_pred_eval"]), is_tp, raw, theo))

    print(f"[{name}] positives={n_pos}, masks re-matched={n_matched}")
    metrics = compute_metrics(adapter, rows)
    save_results(adapter, rows, metrics, seed, n_per_class, n_bg)
    for cls, m in metrics["per_class"].items():
        print(f"   {cls:<11} theo_best={m['theoretical_best']:.4f}  "
              f"Ex-F1 raw={m['ex_f1']:.4f} -> norm={m['ex_f1_norm']:.4f}")
    if len(metrics["per_class"]) > 1:
        print(f"   MACRO Ex-F1 raw={metrics['macro']['ex_f1']:.4f} -> norm={metrics['macro']['ex_f1_norm']:.4f}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=DATASETS)
    p.add_argument("--all", action="store_true")
    args = p.parse_args()
    targets = DATASETS if args.all else [args.dataset]
    if not targets or targets == [None]:
        p.error("pass --dataset <name> or --all")
    for name in targets:
        retrofit(name)


if __name__ == "__main__":
    main()
