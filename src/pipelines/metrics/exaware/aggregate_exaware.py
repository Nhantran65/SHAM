"""
Aggregate per-dataset explainability-aware metrics into one table for the paper.

Reads results/<ds>/exaware_metrics/summary.json for each dataset and writes
results/exaware_metrics_summary.csv (dataset-level macro for multi-class, the
single lesion class for binary datasets).

Usage:
    python -m src.pipelines.metrics.exaware.aggregate_exaware
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DATASETS = {
    "brain_stroke": "brain_stroke",
    "brats2020": "brats2020",
    "isles2022": "isles2022",
    "brisc2025": "brisc2025",
}


METRIC_KEYS = ("ex_precision", "ex_recall", "ex_f1", "mean_iou_TP",
               "ex_precision_norm", "ex_recall_norm", "ex_f1_norm", "mean_niou_TP")


def dataset_level(metrics: dict) -> dict:
    """Macro for multi-class; the single class for binary datasets."""
    per_class = metrics["per_class"]
    if len(per_class) == 1:
        only = next(iter(per_class.values()))
        return {k: only[k] for k in METRIC_KEYS}
    return {k: metrics["macro"][k] for k in METRIC_KEYS}


def main():
    rows = []
    for name, ddir in DATASETS.items():
        path = PROJECT_ROOT / "results" / ddir / "exaware_metrics" / "summary.json"
        if not path.exists():
            print(f"[WARN] missing {path}; skip.")
            continue
        data = json.load(open(path))
        lvl = dataset_level(data["metrics"])
        cfg = data["config"]
        rows.append({"dataset": name, "alpha": cfg["alpha"], "tau": cfg["tau"],
                     **{k: lvl[k] for k in METRIC_KEYS},
                     "n_per_class": cfg["n_per_class"], "num_eval_images": cfg["num_eval_images"]})

    if not rows:
        print("[ERROR] no summaries found.")
        return

    out = PROJECT_ROOT / "results" / "exaware_metrics_summary.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print("NORMALIZED (primary, per-image nIoU = clip(IoU/theoretical,0,1)):")
    print(f"{'dataset':<14}{'alpha':>6}{'tau':>6}{'Ex-P':>9}{'Ex-R':>9}{'Ex-F1':>9}{'mean_nIoU':>11}")
    for r in rows:
        print(f"{r['dataset']:<14}{r['alpha']:>6}{r['tau']:>6}"
              f"{r['ex_precision_norm']:>9.4f}{r['ex_recall_norm']:>9.4f}{r['ex_f1_norm']:>9.4f}{r['mean_niou_TP']:>11.4f}")
    print("\nRAW (reference):")
    print(f"{'dataset':<14}{'Ex-P':>9}{'Ex-R':>9}{'Ex-F1':>9}{'meanIoU':>10}")
    for r in rows:
        print(f"{r['dataset']:<14}{r['ex_precision']:>9.4f}{r['ex_recall']:>9.4f}{r['ex_f1']:>9.4f}{r['mean_iou_TP']:>10.4f}")
    print(f"\n[INFO] Saved: {out}")


if __name__ == "__main__":
    main()
