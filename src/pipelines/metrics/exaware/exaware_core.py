"""
Core evaluation loop and explainability-aware metric computation.

Implements Methodology.tex (Proposed Explainability-Aware Metrics):
    TP^IoU_c = sum_{i: y_i=c & y_pred_eval=c} IoU_i(alpha*, tau)
    Ex-Precision_c = TP^IoU_c / (TP_cls_c + FP_c + eps)
    Ex-Recall_c    = TP^IoU_c / (TP_cls_c + FN_c + eps)
    Ex-F1_c        = 2 TP^IoU_c / (2 TP_cls_c + FP_c + FN_c + eps)
Dataset-level metrics macro-average over C+ (lesion classes only).

Localization credit is given ONLY to classification true positives. SHAM is
always generated against the model's raw predicted class.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from src.core.sham import calculate_gradcam, calculate_shap, calculate_sham, create_sham_explainer
from src.metrics.iou import calculate_iou
from .adapters import BaseAdapter, PROJECT_ROOT

EPS = 1e-8


@dataclass
class Row:
    image_id: str
    y_true: int
    raw_pred_class: int
    y_pred_eval: int
    is_tp_eval: bool
    iou_sham: Optional[float]
    iou_theoretical: Optional[float] = None   # 7x7-CAM ceiling on this image's mask (TP only)


def theoretical_best_iou(mask: np.ndarray, tau: float, fmap: int = 7, size: int = 224) -> float:
    """Upper-bound IoU achievable by a 7x7-bottleneck CAM on this mask, at threshold tau.

    Replicates debug/theoretical_best_iou_*.py: avg-pool the GT mask to fmap x fmap,
    upsample back, then score with the SAME calculate_iou used for raw IoU so the
    raw/theoretical ratio (the paper's normalized IoU) is self-consistent.
    """
    gt = torch.from_numpy(mask.astype(np.float32)).unsqueeze(0).unsqueeze(0)
    low = F.adaptive_avg_pool2d(gt, (fmap, fmap))
    up = F.interpolate(low, size=(size, size), mode="bilinear", align_corners=False)
    return float(calculate_iou(up.squeeze().numpy(), mask, threshold=tau))


def _shap_with_cpu_fallback(explainer, img_tensor, target_class, device):
    try:
        h = calculate_shap(explainer, img_tensor, target_class, device)
        if np.abs(h).max() > 1e-8:
            return h, True
    except Exception as e:
        print(f"  [WARN] SHAP GPU fail: {e}")
    try:
        h = calculate_shap(explainer, img_tensor.cpu(), target_class, torch.device("cpu"))
        return h, np.abs(h).max() > 1e-8
    except Exception as e:
        print(f"  [ERROR] SHAP CPU fallback failed: {e}")
        return np.zeros((224, 224), dtype=np.float32), False


def run_eval(adapter: BaseAdapter, device, seed: int, n_per_class: int, n_bg: int) -> list[Row]:
    transform = adapter.make_transform()
    model, target_layer = adapter.load_model_and_layer(device)
    bg = adapter.build_background(n_bg, seed, transform).to(device)
    explainer = create_sham_explainer(model, bg, device)
    print(f"[INFO] SHAP initialised with {len(bg)} train-split background samples.")

    subset = adapter.collect_subset(seed, n_per_class)
    print(f"[INFO] {adapter.name}: {len(subset)} eval images "
          f"({sum(r.needs_iou for r in subset)} lesion-positive).")

    rows: list[Row] = []
    for rec in tqdm(subset, desc=f"{adapter.name}"):
        img_rgb = adapter.load_image_rgb(rec)
        if img_rgb is None:
            print(f"  [WARN] cannot read image {rec.image_path}; skipping.")
            continue
        x = transform(img_rgb).unsqueeze(0).to(device)

        with torch.no_grad():
            raw_pred = int(torch.argmax(model(x), dim=1).item())
        y_pred_eval = adapter.collapse(raw_pred)
        is_tp = rec.needs_iou and (y_pred_eval == rec.y_true)

        iou = None
        theo = None
        # theoretical ceiling is a mask property -> compute for EVERY positive
        # (TP and FN) so the per-class reference is model-independent.
        if rec.needs_iou:
            mask = adapter.load_mask(rec)
            if mask is None:
                print(f"  [WARN] missing mask for positive {rec.image_id}.")
                if is_tp:
                    iou = 0.0
            else:
                theo = theoretical_best_iou(mask, adapter.tau)
                if is_tp:  # SHAM/IoU credit only for true positives
                    h_gc = calculate_gradcam(model, x, raw_pred, target_layer, device)
                    h_s, shap_ok = _shap_with_cpu_fallback(explainer, x, raw_pred, device)
                    eff_alpha = adapter.alpha if shap_ok else 1.0
                    h_sham = calculate_sham(h_gc, h_s, alpha=eff_alpha, gamma=adapter.gamma,
                                            denoise_threshold=0.0)
                    iou = float(calculate_iou(h_sham, mask, threshold=adapter.tau))

        rows.append(Row(rec.image_id, rec.y_true, raw_pred, y_pred_eval, is_tp, iou, theo))
    return rows


def _normalized_iou(iou: Optional[float], theo: Optional[float]) -> tuple[float, bool]:
    """Per-image normalized IoU = clip(IoU / theoretical, 0, 1).

    Returns (nIoU, was_clipped). u<=EPS (un-localizable lesion) -> 0 credit.
    """
    io = iou or 0.0
    if theo is None or theo <= EPS:
        return 0.0, False
    v = io / theo
    if v > 1.0:
        return 1.0, True
    return max(v, 0.0), False


def compute_metrics(adapter: BaseAdapter, rows: list[Row]) -> dict:
    """Per-class raw + per-image-normalized Ex-metrics, macro-averaged over C+.

    Normalized credit is per-image: nIoU_i = clip(IoU_i / theoretical_i, 0, 1),
    summed over true positives. FN positives earn no credit but still penalize
    via the FN count. `theoretical_best` is reported as a model-independent
    reference = mean 7x7-CAM ceiling over ALL positives of the class.
    """
    per_class = {}
    for c in adapter.positive_classes:
        pos_rows = [r for r in rows if r.y_true == c]            # all positives of class c
        tp_rows = [r for r in pos_rows if r.y_pred_eval == c]
        tp_cls = len(tp_rows)
        fn = len(pos_rows) - tp_cls
        fp = sum(1 for r in rows if r.y_true != c and r.y_pred_eval == c)

        tp_iou = sum((r.iou_sham or 0.0) for r in tp_rows)       # raw credit
        tp_niou, n_clip = 0.0, 0                                  # per-image normalized credit
        for r in tp_rows:
            niou, clipped = _normalized_iou(r.iou_sham, r.iou_theoretical)
            tp_niou += niou
            n_clip += int(clipped)

        # model-independent reference ceiling (over ALL positives of the class)
        theo_all = [r.iou_theoretical for r in pos_rows if r.iou_theoretical is not None]
        theo_ref = float(np.mean(theo_all)) if theo_all else 0.0

        per_class[adapter.class_names[c]] = {
            "TP_cls": tp_cls, "FP": fp, "FN": fn,
            "TP_iou": round(tp_iou, 6),
            "TP_niou": round(tp_niou, 6),
            "theoretical_best": round(theo_ref, 6),
            "n_clipped": n_clip,
            # raw
            "mean_iou_TP": round(tp_iou / tp_cls, 6) if tp_cls else 0.0,
            "ex_precision": round(tp_iou / (tp_cls + fp + EPS), 6),
            "ex_recall": round(tp_iou / (tp_cls + fn + EPS), 6),
            "ex_f1": round(2 * tp_iou / (2 * tp_cls + fp + fn + EPS), 6),
            # normalized (per-image)
            "mean_niou_TP": round(tp_niou / tp_cls, 6) if tp_cls else 0.0,
            "ex_precision_norm": round(tp_niou / (tp_cls + fp + EPS), 6),
            "ex_recall_norm": round(tp_niou / (tp_cls + fn + EPS), 6),
            "ex_f1_norm": round(2 * tp_niou / (2 * tp_cls + fp + fn + EPS), 6),
        }

    keys = ["ex_precision", "ex_recall", "ex_f1", "mean_iou_TP",
            "ex_precision_norm", "ex_recall_norm", "ex_f1_norm", "mean_niou_TP"]
    macro = {k: round(float(np.mean([per_class[n][k] for n in per_class])), 6) for k in keys}
    return {"per_class": per_class, "macro": macro}


def save_results(adapter: BaseAdapter, rows: list[Row], metrics: dict,
                 seed: int, n_per_class: int, n_bg: int) -> Path:
    out_dir = PROJECT_ROOT / "results" / adapter.dataset_dir / "exaware_metrics"
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_path = out_dir / "per_image.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image_id", "y_true", "raw_pred_class", "y_pred_eval",
                    "is_tp_eval", "iou_sham", "iou_theoretical", "niou_sham"])
        for r in rows:
            niou = ""
            if r.is_tp_eval:
                niou = f"{_normalized_iou(r.iou_sham, r.iou_theoretical)[0]:.6f}"
            w.writerow([r.image_id, r.y_true, r.raw_pred_class, r.y_pred_eval, int(r.is_tp_eval),
                        "" if r.iou_sham is None else f"{r.iou_sham:.6f}",
                        "" if r.iou_theoretical is None else f"{r.iou_theoretical:.6f}", niou])

    summary = {
        "dataset": adapter.name,
        "metrics": metrics,
        "config": {
            "model": adapter.model_cfg["model_name"],
            "alpha": adapter.alpha,
            "alpha_src": adapter.alpha_src,
            "tau": adapter.tau,
            "tau_src": adapter.tau_src,
            "gamma": adapter.gamma,
            "gamma_src": "model_cfg.get('sham',{}).get('gamma_correction', 0.9) fallback",
            "tau_grid_provenance": "alpha* grid-search used tau=0.2 (src/pipelines/optimize_alpha.py:459); "
                                   "canonical evaluation uses per-dataset tau above",
            "seed": seed,
            "n_per_class": n_per_class,
            "n_background": n_bg,
            "split": "test",
            "background_split": adapter.background_split(),
            "positive_classes": [adapter.class_names[c] for c in adapter.positive_classes],
            "num_eval_images": len(rows),
        },
    }
    summary_path = out_dir / "summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    return summary_path
