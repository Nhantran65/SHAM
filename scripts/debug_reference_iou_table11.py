#!/usr/bin/env python3
"""Debug Table 11 reference IoU values.

This script recomputes the resolution-aware reference IoU on the final
ConvNeXt test subset, using TP rows and the same internal thresholds used for
the paper-facing alpha sweep tables. It does not compute SHAP/Grad-CAM/SHAM.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.metrics.iou import calculate_iou
from src.pipelines.metrics.exaware.adapters import BaseAdapter, EvalRecord, get_adapter

DATASETS = ["brain_stroke", "brats2020", "brisc2025", "isles2022"]
TAU_OVERRIDES = {
    "brain_stroke": 0.50,
    "brats2020": 0.50,
    "brisc2025": 0.50,
    "isles2022": 0.40,
}
OLD_VALUE_KEYS = {
    ("brain_stroke", "stroke"): ("Brain Stroke", "Stroke"),
    ("brats2020", "has_tumor"): ("BraTS2020", "Has Tumor"),
    ("isles2022", "lesion"): ("ISLES2022", "Stroke"),
    ("brisc2025", "glioma"): ("BRISC2025", "Glioma"),
    ("brisc2025", "meningioma"): ("BRISC2025", "Meningioma"),
    ("brisc2025", "pituitary"): ("BRISC2025", "Pituitary"),
}


def _clean_cell(value: str) -> str:
    value = value.strip()
    value = re.sub(r"^\*\*(.*)\*\*$", r"\1", value)
    return value.replace("`", "").strip()


def read_old_theoretical_values(path: Path) -> dict[tuple[str, str], float]:
    """Read old Table 11 theoretical values from normalized_iou_summary.md."""
    markdown_values: dict[tuple[str, str], float] = {}
    with open(path) as f:
        for line in f:
            if not line.startswith("|") or "---" in line or "Dataset" in line:
                continue
            cells = [_clean_cell(c) for c in line.strip().strip("|").split("|")]
            if len(cells) < 3:
                continue
            dataset, target_class, old_value = cells[0], cells[1], cells[2]
            try:
                markdown_values[(dataset, target_class)] = float(old_value)
            except ValueError:
                continue

    out: dict[tuple[str, str], float] = {}
    for new_key, markdown_key in OLD_VALUE_KEYS.items():
        if markdown_key not in markdown_values:
            raise RuntimeError(f"Missing old theoretical value for {markdown_key} in {path}")
        out[new_key] = markdown_values[markdown_key]
    return out


def infer_feature_map_size(
    model: torch.nn.Module,
    target_layer: torch.nn.Module,
    sample: torch.Tensor,
) -> tuple[int, int, tuple[int, ...]]:
    """Infer spatial size from the Grad-CAM target layer output."""
    captured: dict[str, tuple[int, ...]] = {}

    def hook(_module, _inputs, output):
        if isinstance(output, (tuple, list)):
            output = output[0]
        if not torch.is_tensor(output):
            raise RuntimeError(f"Target-layer output is not a tensor: {type(output)}")
        captured["shape"] = tuple(int(d) for d in output.shape)

    handle = target_layer.register_forward_hook(hook)
    try:
        with torch.no_grad():
            model(sample)
    finally:
        handle.remove()

    if "shape" not in captured:
        raise RuntimeError("Could not infer feature-map shape from target layer.")

    shape = captured["shape"]
    if len(shape) == 4:
        # ConvNeXt/timm blocks may expose NCHW or NHWC. Treat the two small
        # dimensions as spatial when the last dimension is channel-like.
        if shape[1] <= 64 and shape[2] <= 64 and shape[3] > 64:
            return shape[1], shape[2], shape
        return shape[-2], shape[-1], shape
    if len(shape) == 3:
        side = int(round((shape[1] - 1) ** 0.5))
        if side * side == shape[1]:
            return side, side, shape
    raise RuntimeError(f"Unsupported target-layer output shape: {shape}")


def reference_iou(mask: np.ndarray, tau: float, fmap_size: tuple[int, int]) -> float:
    """Resolution-aware reference IoU for one binary mask."""
    mask_f = mask.astype(np.float32)
    height, width = mask_f.shape
    gt = torch.from_numpy(mask_f).unsqueeze(0).unsqueeze(0)
    low = F.adaptive_avg_pool2d(gt, fmap_size)
    up = F.interpolate(low, size=(height, width), mode="bilinear", align_corners=False)
    return float(calculate_iou(up.squeeze().numpy(), mask_f, threshold=tau))


def _first_loadable_positive(adapter: BaseAdapter, subset: list[EvalRecord], transform, device):
    for rec in subset:
        img = adapter.load_image_rgb(rec)
        if img is not None:
            return transform(img).unsqueeze(0).to(device)
    raise RuntimeError(f"No loadable images found for {adapter.name}")


def run_dataset(
    dataset: str,
    device: torch.device,
    seed: int,
    n_per_class: int,
    split: str,
    old_values: dict[tuple[str, str], float],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    adapter = get_adapter(dataset)
    adapter.tau = TAU_OVERRIDES[dataset]
    adapter.tau_src = "debug Table 11 tau override matching paper alpha sweep/table"

    transform = adapter.make_transform()
    model, target_layer = adapter.load_model_and_layer(device)
    subset = adapter.collect_subset(seed, n_per_class, split=split)
    sample = _first_loadable_positive(adapter, subset, transform, device)
    fmap_h, fmap_w, target_shape = infer_feature_map_size(model, target_layer, sample)

    per_image: list[dict[str, Any]] = []
    class_values: dict[int, dict[str, list[float]]] = defaultdict(lambda: {"all": [], "tp": []})
    counts: dict[int, dict[str, int]] = defaultdict(lambda: {"positive": 0, "tp": 0})

    for rec in tqdm(subset, desc=f"{dataset} reference IoU"):
        if not rec.needs_iou:
            continue
        mask = adapter.load_mask(rec)
        img = adapter.load_image_rgb(rec)
        if mask is None or img is None:
            continue

        x = transform(img).unsqueeze(0).to(device)
        with torch.no_grad():
            raw_pred_class = int(torch.argmax(model(x), dim=1).item())
        y_pred_eval = adapter.collapse(raw_pred_class)
        is_tp_eval = y_pred_eval == rec.y_true
        target_class = adapter.class_names[rec.y_true]

        ref = reference_iou(mask, adapter.tau, (fmap_h, fmap_w))
        counts[rec.y_true]["positive"] += 1
        class_values[rec.y_true]["all"].append(ref)
        if is_tp_eval:
            counts[rec.y_true]["tp"] += 1
            class_values[rec.y_true]["tp"].append(ref)

        per_image.append({
            "dataset": dataset,
            "target_class": target_class,
            "image_id": rec.image_id,
            "y_true": rec.y_true,
            "raw_pred_class": raw_pred_class,
            "y_pred_eval": y_pred_eval,
            "is_tp_eval": int(is_tp_eval),
            "old_theoretical_iou_existing_if_any": "",
            "new_reference_iou": ref,
            "tau": adapter.tau,
            "feature_map_size": f"{fmap_h}x{fmap_w}",
        })

    summary_rows: list[dict[str, Any]] = []
    for cls_id in adapter.positive_classes:
        cls_name = adapter.class_names[cls_id]
        old_value = old_values[(dataset, cls_name)]
        tp_vals = class_values[cls_id]["tp"]
        all_vals = class_values[cls_id]["all"]
        new_tp = float(np.mean(tp_vals)) if tp_vals else 0.0
        new_all = float(np.mean(all_vals)) if all_vals else 0.0
        delta_abs = new_tp - old_value
        delta_pct = (delta_abs / old_value * 100.0) if old_value else 0.0
        summary_rows.append({
            "dataset": dataset,
            "target_class": cls_name,
            "tau": adapter.tau,
            "feature_map_size": f"{fmap_h}x{fmap_w}",
            "n_positive": counts[cls_id]["positive"],
            "n_tp": counts[cls_id]["tp"],
            "old_theoretical_max_iou": old_value,
            "new_reference_iou_tp": new_tp,
            "delta_abs": delta_abs,
            "delta_pct": delta_pct,
            "new_reference_iou_all_positive": new_all,
        })

    manifest_entry = {
        "dataset": dataset,
        "model": adapter.model_cfg["model_name"],
        "tau": adapter.tau,
        "feature_map_size": f"{fmap_h}x{fmap_w}",
        "target_layer_output_shape": target_shape,
        "split": split,
        "seed": seed,
        "n_per_class": n_per_class,
        "num_subset_records": len(subset),
    }
    return summary_rows, per_image, manifest_entry


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise RuntimeError(f"No rows to write for {path}")
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow({
                k: f"{v:.6f}" if isinstance(v, float) else v
                for k, v in row.items()
            })


def write_markdown(path: Path, rows: list[dict[str, Any]]) -> None:
    headers = list(rows[0].keys())
    with open(path, "w") as f:
        f.write("# Reference IoU Debug For Table 11\n\n")
        f.write("ConvNeXt test subset, TP-row reference IoU. Thresholds are debug metadata.\n\n")
        f.write("| " + " | ".join(headers) + " |\n")
        f.write("| " + " | ".join(":---" if i < 2 or i == 3 else "---:" for i in range(len(headers))) + " |\n")
        for row in rows:
            values = []
            for h in headers:
                value = row[h]
                if isinstance(value, float):
                    values.append(f"{value:.6f}")
                else:
                    values.append(str(value))
            f.write("| " + " | ".join(values) + " |\n")


def parse_args():
    parser = argparse.ArgumentParser(description="Debug Table 11 reference IoU values.")
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n_per_class", type=int, default=63)
    parser.add_argument("--split", default="test", choices=["test", "val"])
    parser.add_argument("--out_dir", default="results/reference_iou_debug_20260706")
    parser.add_argument("--old_summary", default="normalized_iou_summary.md")
    return parser.parse_args()


def resolve_device(device_arg: str) -> torch.device:
    if not torch.cuda.is_available() or not device_arg.startswith("cuda"):
        return torch.device("cpu")

    count = torch.cuda.device_count()
    if device_arg == "cuda":
        return torch.device("cuda")

    try:
        requested_idx = int(device_arg.split(":", 1)[1])
    except (IndexError, ValueError):
        return torch.device(device_arg)

    if requested_idx >= count:
        print(
            f"[WARN] Requested {device_arg}, but only {count} CUDA device(s) are visible. "
            "Using cuda:0. This usually happens when CUDA_VISIBLE_DEVICES remaps GPU ids."
        )
        return torch.device("cuda:0")
    return torch.device(device_arg)


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    out_dir = PROJECT_ROOT / args.out_dir
    old_values = read_old_theoretical_values(PROJECT_ROOT / args.old_summary)

    all_summary: list[dict[str, Any]] = []
    all_per_image: list[dict[str, Any]] = []
    manifest = {
        "purpose": "Debug Table 11 Reference IoU against old normalized_iou_summary.md values.",
        "protocol": "ConvNeXt, test subset, TP rows for summary reference; all-positive reference included for comparison.",
        "old_summary_source": args.old_summary,
        "tau_overrides": TAU_OVERRIDES,
        "datasets": [],
    }

    for dataset in DATASETS:
        summary_rows, per_image_rows, manifest_entry = run_dataset(
            dataset=dataset,
            device=device,
            seed=args.seed,
            n_per_class=args.n_per_class,
            split=args.split,
            old_values=old_values,
        )
        all_summary.extend(summary_rows)
        all_per_image.extend(per_image_rows)
        manifest["datasets"].append(manifest_entry)

    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(out_dir / "reference_iou_comparison.csv", all_summary)
    write_markdown(out_dir / "reference_iou_comparison.md", all_summary)
    write_csv(out_dir / "per_image_reference_iou.csv", all_per_image)
    with open(out_dir / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"[INFO] Wrote {out_dir / 'reference_iou_comparison.md'}")
    for row in all_summary:
        print(
            f"{row['dataset']:<13} {row['target_class']:<11} "
            f"old={row['old_theoretical_max_iou']:.4f} "
            f"new_tp={row['new_reference_iou_tp']:.4f} "
            f"delta={row['delta_abs']:+.4f} ({row['delta_pct']:+.1f}%)"
        )


if __name__ == "__main__":
    main()
