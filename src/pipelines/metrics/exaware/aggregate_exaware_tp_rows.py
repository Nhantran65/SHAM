"""
Aggregate final TP-row scalar-normalized explainability-aware metrics.

This is the final paper-facing aggregation after the TP-row normalization decision:
    theoretical_best_TP,c = mean(theoretical_i for i in TP rows of class c)
    TP_IoU_norm,c = TP_IoU_raw,c / theoretical_best_TP,c

It reads the existing per_image.csv files, so it does not rerun the model/SHAP.

Usage:
    python -m src.pipelines.metrics.exaware.aggregate_exaware_tp_rows
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

EPS = 1e-8

DATASETS = ["brain_stroke", "brats2020", "isles2022", "brisc2025"]

CLASS_MAPS = {
    "brain_stroke": {"stroke": 1},
    "brats2020": {"has_tumor": 1},
    "isles2022": {"lesion": 1},
    "brisc2025": {"glioma": 0, "meningioma": 1, "pituitary": 2},
}


def _load_rows(dataset: str) -> list[dict]:
    path = PROJECT_ROOT / "results" / dataset / "exaware_metrics" / "per_image.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _safe_float(value: str) -> float | None:
    return None if value == "" else float(value)


def _class_metrics(rows: list[dict], cls_id: int) -> dict:
    pos_rows = [r for r in rows if int(r["y_true"]) == cls_id]
    tp_rows = [r for r in pos_rows if int(r["y_pred_eval"]) == cls_id]
    fp = sum(1 for r in rows if int(r["y_true"]) != cls_id and int(r["y_pred_eval"]) == cls_id)
    fn = len(pos_rows) - len(tp_rows)
    tp_cls = len(tp_rows)

    tp_iou = sum(_safe_float(r["iou_sham"]) or 0.0 for r in tp_rows)
    theo_vals = [_safe_float(r["iou_theoretical"]) for r in tp_rows]
    theo_vals = [v for v in theo_vals if v is not None]
    theoretical_best_tp = sum(theo_vals) / len(theo_vals) if theo_vals else 0.0
    tp_iou_norm = tp_iou / max(theoretical_best_tp, EPS)

    denom_p = tp_cls + fp + EPS
    denom_r = tp_cls + fn + EPS
    denom_f = 2 * tp_cls + fp + fn + EPS

    return {
        "TP_cls": tp_cls,
        "FP": fp,
        "FN": fn,
        "TP_iou": tp_iou,
        "mean_iou_TP": tp_iou / tp_cls if tp_cls else 0.0,
        "theoretical_best_TP": theoretical_best_tp,
        "TP_iou_norm": tp_iou_norm,
        "mean_iou_TP_norm": tp_iou_norm / tp_cls if tp_cls else 0.0,
        "ex_precision_raw": tp_iou / denom_p,
        "ex_recall_raw": tp_iou / denom_r,
        "ex_f1_raw": 2 * tp_iou / denom_f,
        "ex_precision_norm_tp": tp_iou_norm / denom_p,
        "ex_recall_norm_tp": tp_iou_norm / denom_r,
        "ex_f1_norm_tp": 2 * tp_iou_norm / denom_f,
    }


def _mean(items: list[float]) -> float:
    return sum(items) / len(items)


def _dataset_metrics(dataset: str) -> dict:
    rows = _load_rows(dataset)
    summary_path = PROJECT_ROOT / "results" / dataset / "exaware_metrics" / "summary.json"
    with open(summary_path) as f:
        cfg = json.load(f)["config"]

    per_class = {
        name: _class_metrics(rows, cls_id)
        for name, cls_id in CLASS_MAPS[dataset].items()
    }

    if len(per_class) == 1:
        m = next(iter(per_class.values()))
        theoretical_best_tp = m["theoretical_best_TP"]
    else:
        m = {
            key: _mean([v[key] for v in per_class.values()])
            for key in (
                "ex_precision_raw", "ex_recall_raw", "ex_f1_raw", "mean_iou_TP",
                "ex_precision_norm_tp", "ex_recall_norm_tp", "ex_f1_norm_tp",
                "mean_iou_TP_norm",
            )
        }
        theoretical_best_tp = ""

    return {
        "dataset": dataset,
        "alpha": cfg["alpha"],
        "tau": cfg["tau"],
        "ex_precision_raw": m["ex_precision_raw"],
        "ex_recall_raw": m["ex_recall_raw"],
        "ex_f1_raw": m["ex_f1_raw"],
        "mean_iou_TP": m["mean_iou_TP"],
        "theoretical_best_TP": theoretical_best_tp,
        "ex_precision_norm_tp": m["ex_precision_norm_tp"],
        "ex_recall_norm_tp": m["ex_recall_norm_tp"],
        "ex_f1_norm_tp": m["ex_f1_norm_tp"],
        "mean_iou_TP_norm_tp": m["mean_iou_TP_norm"],
        "n_per_class": cfg["n_per_class"],
        "num_eval_images": cfg["num_eval_images"],
    }


def _format(value):
    if value == "":
        return ""
    if isinstance(value, float):
        return f"{value:.6f}"
    return value


def main():
    out = PROJECT_ROOT / "results" / "exaware_metrics_summary_tp_rows.csv"
    rows = [_dataset_metrics(ds) for ds in DATASETS]
    fieldnames = list(rows[0].keys())
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: _format(v) for k, v in row.items()})

    print(f"{'dataset':<14}{'Ex-P raw':>10}{'Ex-R raw':>10}{'Ex-F1 raw':>11}"
          f"{'Ex-P norm':>11}{'Ex-R norm':>11}{'Ex-F1 norm':>12}")
    for row in rows:
        print(f"{row['dataset']:<14}"
              f"{row['ex_precision_raw']:>10.4f}{row['ex_recall_raw']:>10.4f}{row['ex_f1_raw']:>11.4f}"
              f"{row['ex_precision_norm_tp']:>11.4f}{row['ex_recall_norm_tp']:>11.4f}"
              f"{row['ex_f1_norm_tp']:>12.4f}")
    print(f"\n[INFO] Saved: {out}")


if __name__ == "__main__":
    main()
