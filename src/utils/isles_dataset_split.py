"""
ISLES2022 stratified dataset splitting utilities.

This module promotes the benchmark split logic from ad-hoc scripts into
the official source tree. It creates train/val/test slice datasets with
manifests and mask files for downstream training/evaluation pipelines.
"""

from __future__ import annotations

from collections import defaultdict
from functools import partial
from multiprocessing import Pool, cpu_count
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split


def find_brain_boundary(
    volume: np.ndarray, intensity_threshold: float = 20, min_nonzero_ratio: float = 0.10
) -> Tuple[int, int]:
    """Find start/end slice indices where brain tissue is present."""
    num_slices = volume.shape[2]
    brain_slices = []

    for i in range(num_slices):
        slice_2d = volume[:, :, i]
        mean_intensity = slice_2d.mean()
        nonzero_ratio = np.count_nonzero(slice_2d) / slice_2d.size
        if mean_intensity > intensity_threshold and nonzero_ratio > min_nonzero_ratio:
            brain_slices.append(i)

    if not brain_slices:
        return int(num_slices * 0.2), int(num_slices * 0.8)
    return brain_slices[0], brain_slices[-1]


def is_valid_brain_slice(
    img_slice: np.ndarray, min_mean_intensity: float = 15, min_std: float = 5, min_nonzero_ratio: float = 0.10
) -> bool:
    """Check if a single slice contains meaningful brain tissue."""
    mean_intensity = img_slice.mean()
    std_dev = img_slice.std()
    nonzero_ratio = np.count_nonzero(img_slice) / img_slice.size
    return mean_intensity > min_mean_intensity and std_dev > min_std and nonzero_ratio > min_nonzero_ratio


def normalize_image(img: np.ndarray) -> np.ndarray:
    """Normalize image to 0-255 with percentile clipping."""
    img = img.astype(float)
    p2, p98 = np.percentile(img, (2, 98))
    if p98 > p2:
        img = np.clip(img, p2, p98)
        img = (img - p2) / (p98 - p2) * 255
    else:
        img = np.full_like(img, 128)
    return img.astype(np.uint8)


def sample_stratified_brain_aware(brain_start: int, brain_end: int, n_samples: int = 16) -> List[int]:
    """Sample slices evenly within [brain_start, brain_end]."""
    brain_range = brain_end - brain_start
    if brain_range < n_samples:
        return list(range(brain_start, brain_end + 1))

    positions = np.linspace(0.1, 0.9, n_samples)
    slice_indices = [int(brain_start + pos * brain_range) for pos in positions]
    slice_indices = [max(brain_start, min(idx, brain_end)) for idx in slice_indices]
    return sorted(list(set(slice_indices)))


def compute_isles_case_features(case_dict: Dict[str, Path]) -> Dict[str, float]:
    """Compute lesion profile for stratified case-level split."""
    flair = nib.load(str(case_dict["flair"])).get_fdata()
    mask = nib.load(str(case_dict["mask"])).get_fdata()

    min_slices = min(flair.shape[2], mask.shape[2])
    flair = flair[:, :, :min_slices]
    mask = mask[:, :, :min_slices]

    brain_start, brain_end = find_brain_boundary(flair)
    brain_slice_indices = list(range(brain_start, brain_end + 1))
    if not brain_slice_indices:
        return {"has_lesion": 0, "pos_rate": 0.0}

    positive_indices = [idx for idx in brain_slice_indices if mask[:, :, idx].sum() > 0]
    has_lesion = int(len(positive_indices) > 0)
    pos_rate = len(positive_indices) / len(brain_slice_indices)
    return {"has_lesion": has_lesion, "pos_rate": float(pos_rate)}


def build_isles_stratify_labels(cases: List[Dict[str, Path]]) -> List[str]:
    """Build robust strata labels to reduce split mismatch."""
    features = [compute_isles_case_features(case) for case in cases]
    df = pd.DataFrame(features)
    pos_bins = pd.qcut(df["pos_rate"], q=3, labels=False, duplicates="drop")
    pos_bins = pd.Series(pos_bins).fillna(0).astype(int)
    has_lesion = df["has_lesion"].astype(int)
    labels = [f"h{h}_p{p}" for h, p in zip(has_lesion, pos_bins)]

    counts = pd.Series(labels).value_counts()
    return [label if counts[label] >= 3 else "rare" for label in labels]


def process_isles_volume(case_dict: Dict[str, Path], slices_per_volume: int) -> List[Dict]:
    """Process one ISLES volume into sampled slice records."""
    case_id = case_dict["id"]
    flair = nib.load(str(case_dict["flair"])).get_fdata()
    mask = nib.load(str(case_dict["mask"])).get_fdata()

    min_slices = min(flair.shape[2], mask.shape[2])
    flair = flair[:, :, :min_slices]
    mask = mask[:, :, :min_slices]

    brain_start, brain_end = find_brain_boundary(flair)
    slice_indices = sample_stratified_brain_aware(brain_start, brain_end, slices_per_volume)

    extracted_slices = []
    for slice_idx in slice_indices:
        img_slice = flair[:, :, slice_idx]
        mask_slice = mask[:, :, slice_idx]
        if not is_valid_brain_slice(img_slice):
            continue

        label = 1 if mask_slice.sum() > 0 else 0
        denom = max(1, brain_end - brain_start)
        rel_pos = float(np.clip((slice_idx - brain_start) / denom, 0.0, 1.0))

        if rel_pos < 0.33:
            region = "lower"
        elif rel_pos < 0.67:
            region = "middle"
        else:
            region = "upper"

        extracted_slices.append(
            {
                "volume_id": case_id,
                "slice_idx": slice_idx,
                "relative_pos": rel_pos,
                "region": region,
                "label": label,
                "img": img_slice,
                "mask": mask_slice,
            }
        )
    return extracted_slices


def save_slices(slices: List[Dict], split: str, dataset_name: str, output_root: Path) -> pd.DataFrame:
    """Save sampled slices and split manifest."""
    split_dir = output_root / f"{dataset_name}_stratified" / split
    split_dir.mkdir(parents=True, exist_ok=True)
    (split_dir / "positive").mkdir(exist_ok=True)
    (split_dir / "negative").mkdir(exist_ok=True)

    manifest_rows = []
    for slice_data in slices:
        volume_id = slice_data["volume_id"]
        slice_idx = slice_data["slice_idx"]
        label = slice_data["label"]
        rel_pos = slice_data["relative_pos"]
        region = slice_data["region"]

        subdir = "positive" if label == 1 else "negative"

        img_filename = f"{volume_id}_slice{slice_idx:03d}.png"
        img_path = split_dir / subdir / img_filename
        img = normalize_image(slice_data["img"])
        Image.fromarray(img, mode="L").save(img_path)

        mask_filename = f"{volume_id}_slice{slice_idx:03d}_mask.png"
        mask_path = split_dir / subdir / mask_filename
        mask = (slice_data["mask"] > 0).astype(np.uint8) * 255
        if mask.shape != img.shape:
            mask_pil = Image.fromarray(mask, mode="L")
            mask_pil = mask_pil.resize(img.shape[::-1], Image.NEAREST)
            mask = np.array(mask_pil)
        Image.fromarray(mask, mode="L").save(mask_path)

        manifest_rows.append(
            {
                "image_path": str(img_path.relative_to(output_root)),
                "mask_path": str(mask_path.relative_to(output_root)),
                "label": label,
                "volume_id": volume_id,
                "slice_idx": slice_idx,
                "relative_pos": f"{rel_pos:.3f}",
                "region": region,
            }
        )

    manifest_df = pd.DataFrame(manifest_rows)
    manifest_df.to_csv(split_dir / f"{split}_manifest.csv", index=False)
    return manifest_df


def plot_distribution(all_slices: List[Dict], dataset_name: str, output_root: Path) -> Path:
    """Generate dataset distribution plot."""
    rel_positions = [s["relative_pos"] for s in all_slices]
    labels = [s["label"] for s in all_slices]
    regions = [s["region"] for s in all_slices]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    ax1 = axes[0, 0]
    ax1.hist(rel_positions, bins=20, edgecolor="black", alpha=0.7, color="steelblue")
    ax1.set_xlabel("Normalized Slice Position (0-1)")
    ax1.set_ylabel("Count")
    ax1.set_title(f"{dataset_name.upper()}: Slice Distribution (Stratified)")
    ax1.axhline(y=len(rel_positions) / 20, color="red", linestyle="--", label="Expected (uniform)")
    ax1.legend()

    ax2 = axes[0, 1]
    tercile_counts = {
        "Lower (0-33%)": sum(1 for r in rel_positions if r < 0.33),
        "Middle (33-67%)": sum(1 for r in rel_positions if 0.33 <= r < 0.67),
        "Upper (67-100%)": sum(1 for r in rel_positions if r >= 0.67),
    }
    ax2.bar(tercile_counts.keys(), tercile_counts.values(), color=["coral", "skyblue", "lightgreen"])
    ax2.set_ylabel("Count")
    ax2.set_title("Distribution by Brain Region")
    ax2.axhline(y=len(rel_positions) / 3, color="red", linestyle="--", label="Expected (33.3%)")
    ax2.legend()

    ax3 = axes[1, 0]
    label_counts = {
        "Negative (0)": sum(1 for l in labels if l == 0),
        "Positive (1)": sum(1 for l in labels if l == 1),
    }
    ax3.bar(label_counts.keys(), label_counts.values(), color=["gray", "red"])
    ax3.set_ylabel("Count")
    ax3.set_title("Label Distribution")

    ax4 = axes[1, 1]
    region_label = defaultdict(lambda: {"positive": 0, "negative": 0})
    for region, label in zip(regions, labels):
        if label == 1:
            region_label[region]["positive"] += 1
        else:
            region_label[region]["negative"] += 1
    region_names = sorted(region_label.keys())
    pos_counts = [region_label[r]["positive"] for r in region_names]
    neg_counts = [region_label[r]["negative"] for r in region_names]

    x = np.arange(len(region_names))
    width = 0.35
    ax4.bar(x - width / 2, neg_counts, width, label="Negative", color="gray")
    ax4.bar(x + width / 2, pos_counts, width, label="Positive", color="red")
    ax4.set_xlabel("Brain Region")
    ax4.set_ylabel("Count")
    ax4.set_title("Label Distribution by Region")
    ax4.set_xticks(x)
    ax4.set_xticklabels(region_names)
    ax4.legend()

    plt.tight_layout()
    plot_path = output_root / f"{dataset_name}_distribution.png"
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close()
    return plot_path


def create_isles2022_stratified_dataset(
    isles_root: Path,
    output_root: Path,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    slices_per_volume: int = 16,
    random_seed: int = 42,
    num_workers: int | None = None,
) -> Dict[str, int]:
    """
    Create ISLES2022 stratified slice dataset under output_root.

    Returns split/sample summary for logging.
    """
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-8:
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0")

    np.random.seed(random_seed)
    if num_workers is None:
        num_workers = min(16, max(1, int(cpu_count() * 0.2)))

    cases = []
    for subdir in sorted(isles_root.glob("sub-strokecase*")):
        if subdir.is_dir() and "derivatives" not in str(subdir):
            case_id = subdir.name
            flair_path = subdir / "ses-0001" / "anat" / f"{case_id}_ses-0001_FLAIR.nii"
            mask_path = isles_root / "derivatives" / case_id / "ses-0001" / f"{case_id}_ses-0001_msk.nii"
            if flair_path.exists() and mask_path.exists():
                cases.append({"id": case_id, "flair": flair_path, "mask": mask_path})

    stratify_labels = build_isles_stratify_labels(cases)
    try:
        train_cases, temp_cases, _, temp_labels = train_test_split(
            cases,
            stratify_labels,
            test_size=(val_ratio + test_ratio),
            random_state=random_seed,
            stratify=stratify_labels,
        )
        val_cases, test_cases = train_test_split(
            temp_cases,
            test_size=test_ratio / (val_ratio + test_ratio),
            random_state=random_seed,
            stratify=temp_labels,
        )
    except ValueError:
        train_cases, temp_cases = train_test_split(
            cases, test_size=(val_ratio + test_ratio), random_state=random_seed
        )
        val_cases, test_cases = train_test_split(
            temp_cases, test_size=test_ratio / (val_ratio + test_ratio), random_state=random_seed
        )

    split_map = {"train": train_cases, "val": val_cases, "test": test_cases}
    all_extracted = []
    for split_name, split_cases in split_map.items():
        process_func = partial(process_isles_volume, slices_per_volume=slices_per_volume)
        with Pool(num_workers) as pool:
            results = pool.map(process_func, split_cases)
        split_slices = [s for chunk in results for s in chunk]
        all_extracted.extend(split_slices)
        save_slices(split_slices, split_name, "isles2022", output_root)

    plot_distribution(all_extracted, "isles2022", output_root)
    return {
        "cases_total": len(cases),
        "cases_train": len(train_cases),
        "cases_val": len(val_cases),
        "cases_test": len(test_cases),
        "slices_total": len(all_extracted),
    }


__all__ = [
    "create_isles2022_stratified_dataset",
    "find_brain_boundary",
    "is_valid_brain_slice",
    "sample_stratified_brain_aware",
]

