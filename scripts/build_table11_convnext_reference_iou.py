#!/usr/bin/env python3
"""Build the ConvNeXt Table 11-style normalized IoU table.

Inputs are the final ConvNeXt alpha-sweep metadata files, which already use
TP-row scalar normalization and the selected paper-facing thresholds. The
public Markdown table intentionally omits threshold settings.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = PROJECT_ROOT / "results" / "paper_alpha_sweep_final_no_threshold_20260705"
DATA_DIR = OUT_DIR / "data"

DATASETS = [
    ("brain_stroke", "Brain Stroke", {"stroke": "Stroke"}, "Normal"),
    ("brats2020", "BraTS2020", {"has_tumor": "Tumor"}, "No Tumor"),
    (
        "brisc2025",
        "BRISC2025",
        {"glioma": "Glioma", "meningioma": "Meningioma", "pituitary": "Pituitary"},
        "No Tumor",
    ),
    ("isles2022", "ISLES2022", {"lesion": "Stroke"}, "Normal"),
]


def _fmt(value: float | str) -> str:
    if isinstance(value, str):
        return value
    return f"{value:.4f}"


def _read_metadata(dataset: str) -> dict:
    path = DATA_DIR / f"{dataset}_alpha_sweep_full_metadata.json"
    with open(path) as f:
        return json.load(f)


def build_rows() -> tuple[list[dict], list[dict]]:
    public_rows: list[dict] = []
    debug_rows: list[dict] = []

    for dataset, label, class_labels, negative_label in DATASETS:
        public_rows.append({
            "section": "Negative / no-lesion classes",
            "dataset": label,
            "target_class": negative_label,
            "reference_iou_raw": "N/A",
            "reference_norm": "N/A",
            "gradcam": "N/A",
            "shap": "N/A",
            "sham": "N/A",
        })

    for dataset, label, class_labels, _negative_label in DATASETS:
        meta = _read_metadata(dataset)
        alpha = float(meta["optimal_alpha_on_subset"])
        alpha_key = f"{alpha:.1f}"
        tau = float(meta["config"]["tau"])

        for cls_key, target_label in class_labels.items():
            cls_data = meta["per_class"][cls_key]
            ref_iou = float(cls_data["theoretical_best_TP"])
            gradcam = float(cls_data["alpha_results"]["1.0"]["mean_iou_norm_TP"])
            shap = float(cls_data["alpha_results"]["0.0"]["mean_iou_norm_TP"])
            sham = float(cls_data["alpha_results"][alpha_key]["mean_iou_norm_TP"])

            row = {
                "section": "Lesion-positive classes",
                "dataset": label,
                "target_class": target_label,
                "reference_iou_raw": ref_iou,
                "reference_norm": 1.0,
                "gradcam": gradcam,
                "shap": shap,
                "sham": sham,
            }
            public_rows.append(row)

            debug_rows.append({
                **row,
                "source_dataset_key": dataset,
                "source_class_key": cls_key,
                "alpha_for_sham": alpha,
                "tau_internal": tau,
                "n_tp": int(cls_data["tp_count"]),
                "raw_iou_gradcam": float(cls_data["alpha_results"]["1.0"]["mean_iou_raw_TP"]),
                "raw_iou_shap": float(cls_data["alpha_results"]["0.0"]["mean_iou_raw_TP"]),
                "raw_iou_sham": float(cls_data["alpha_results"][alpha_key]["mean_iou_raw_TP"]),
                "metadata_source": str(
                    (DATA_DIR / f"{dataset}_alpha_sweep_full_metadata.json").relative_to(PROJECT_ROOT)
                ),
            })

    return public_rows, debug_rows


def write_public_markdown(rows: list[dict]) -> Path:
    path = OUT_DIR / "table11_convnext_reference_iou_no_threshold.md"
    with open(path, "w") as f:
        f.write("# Table 11 - ConvNeXt Class-wise Normalized IoU\n\n")
        f.write(
            "TP-row scalar normalized mean IoU. `Reference IoU (raw)` is the "
            "denominator used for normalization; `Reference` is normalized to "
            "1.000. Threshold settings are intentionally omitted from this "
            "paper-facing table.\n\n"
        )
        f.write("| Section | Dataset | Target Class | Reference IoU (raw) | Reference | Grad-CAM | SHAP | SHAM |\n")
        f.write("| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |\n")
        for row in rows:
            best_method = None
            if row["section"] == "Lesion-positive classes":
                method_values = {
                    "gradcam": float(row["gradcam"]),
                    "shap": float(row["shap"]),
                    "sham": float(row["sham"]),
                }
                best_method = max(method_values, key=method_values.get)

            values = []
            for key in [
                "section",
                "dataset",
                "target_class",
                "reference_iou_raw",
                "reference_norm",
                "gradcam",
                "shap",
                "sham",
            ]:
                value = _fmt(row[key])
                if key == best_method:
                    value = f"**{value}**"
                values.append(value)
            f.write("| " + " | ".join(values) + " |\n")
    return path


def write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow({
                key: f"{value:.6f}" if isinstance(value, float) else value
                for key, value in row.items()
            })


def main() -> None:
    public_rows, debug_rows = build_rows()
    write_public_markdown(public_rows)
    write_csv(OUT_DIR / "table11_convnext_reference_iou_no_threshold.csv", public_rows)
    write_csv(OUT_DIR / "table11_convnext_reference_iou_debug.csv", debug_rows)
    print(f"[INFO] Wrote {OUT_DIR / 'table11_convnext_reference_iou_no_threshold.md'}")
    print(f"[INFO] Wrote {OUT_DIR / 'table11_convnext_reference_iou_no_threshold.csv'}")
    print(f"[INFO] Wrote {OUT_DIR / 'table11_convnext_reference_iou_debug.csv'}")


if __name__ == "__main__":
    main()
