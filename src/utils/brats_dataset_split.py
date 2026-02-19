"""
BraTS2020 stratified split utility (volume-level).

Creates train/val/test CSV splits by stratifying on volume-level lesion profile,
then expanding selected volumes back to slice-level rows.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def _build_volume_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute per-volume features used for stratification."""
    work_df = df.copy()
    work_df["tumor_pixels"] = (
        work_df["label0_pxl_cnt"] + work_df["label1_pxl_cnt"] + work_df["label2_pxl_cnt"]
    )

    per_volume = (
        work_df.groupby("volume")
        .agg(
            n_slices=("slice", "size"),
            positive_slices=("target", "sum"),
            pos_rate=("target", "mean"),
            tumor_sum=("tumor_pixels", "sum"),
            tumor_mean=("tumor_pixels", "mean"),
        )
        .reset_index()
    )
    per_volume["has_lesion"] = (per_volume["tumor_sum"] > 0).astype(int)
    return per_volume


def _safe_qbin(series: pd.Series, q: int = 3) -> pd.Series:
    """Quantile bins with graceful fallback when duplicates exist."""
    try:
        bins = pd.qcut(series, q=q, labels=False, duplicates="drop")
        bins = pd.Series(bins).fillna(0).astype(int)
    except ValueError:
        bins = pd.Series(np.zeros(len(series), dtype=int))
    return bins


def _build_stratify_labels(features: pd.DataFrame) -> List[str]:
    """
    Build robust stratification labels from lesion profile.

    We combine:
    - has_lesion
    - pos_rate tertile
    - tumor_mean tertile
    """
    pos_bins = _safe_qbin(features["pos_rate"], q=3)
    tumor_bins = _safe_qbin(features["tumor_mean"], q=3)

    labels = [
        f"h{h}_p{p}_t{t}"
        for h, p, t in zip(features["has_lesion"].astype(int), pos_bins, tumor_bins)
    ]
    counts = pd.Series(labels).value_counts()
    return [label if counts[label] >= 3 else "rare" for label in labels]


def _print_split_stats(split_name: str, split_df: pd.DataFrame) -> None:
    """Print compact diagnostic stats for one split."""
    features = _build_volume_features(split_df)
    print(
        f"{split_name:<5} | rows={len(split_df):>6} | volumes={features.shape[0]:>4} | "
        f"pos_rate(mean±std)={features['pos_rate'].mean():.4f}±{features['pos_rate'].std():.4f} | "
        f"tumor_mean(mean)={features['tumor_mean'].mean():.1f}"
    )


def _split_volumes(
    volumes: Sequence[int],
    labels: Sequence[str],
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    random_seed: int,
) -> Tuple[set[int], set[int], set[int]]:
    """Split volume ids with stratify fallback."""
    try:
        train_vols, temp_vols, _, temp_labels = train_test_split(
            volumes,
            labels,
            test_size=(val_ratio + test_ratio),
            random_state=random_seed,
            stratify=labels,
        )
        val_vols, test_vols = train_test_split(
            temp_vols,
            test_size=test_ratio / (val_ratio + test_ratio),
            random_state=random_seed,
            stratify=temp_labels,
        )
    except ValueError:
        train_vols, temp_vols = train_test_split(
            volumes,
            test_size=(val_ratio + test_ratio),
            random_state=random_seed,
        )
        val_vols, test_vols = train_test_split(
            temp_vols,
            test_size=test_ratio / (val_ratio + test_ratio),
            random_state=random_seed,
        )
    return set(train_vols), set(val_vols), set(test_vols)


def _smd(a: pd.Series, b: pd.Series) -> float:
    pooled = np.sqrt((a.std() ** 2 + b.std() ** 2) / 2)
    if pooled == 0:
        return 0.0
    return float((b.mean() - a.mean()) / pooled)


def _fairness_score(
    train_features: pd.DataFrame,
    val_features: pd.DataFrame,
    test_features: pd.DataFrame,
) -> float:
    """
    Lower is better.

    Penalizes:
    - shifted mean (SMD) for pos_rate and tumor_mean
    - bin-distribution mismatch for pos_rate tertiles
    """
    score = 0.0
    for candidate in (val_features, test_features):
        score += abs(_smd(train_features["pos_rate"], candidate["pos_rate"]))
        score += abs(_smd(train_features["tumor_mean"], candidate["tumor_mean"]))

    all_pos = pd.concat(
        [train_features["pos_rate"], val_features["pos_rate"], test_features["pos_rate"]]
    )
    q1, q2 = np.quantile(all_pos, [1 / 3, 2 / 3])
    train_bins = np.digitize(train_features["pos_rate"], [q1, q2], right=True)
    train_props = (
        pd.Series(train_bins).value_counts(normalize=True).reindex([0, 1, 2], fill_value=0)
    )
    for candidate in (val_features, test_features):
        cand_bins = np.digitize(candidate["pos_rate"], [q1, q2], right=True)
        cand_props = (
            pd.Series(cand_bins).value_counts(normalize=True).reindex([0, 1, 2], fill_value=0)
        )
        score += float(np.abs(train_props - cand_props).sum())
    return float(score)


def _pick_best_split_by_seed(
    filtered_df: pd.DataFrame,
    per_volume: pd.DataFrame,
    labels: Sequence[str],
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    base_seed: int,
    seed_search_trials: int,
) -> Tuple[set[int], set[int], set[int], int, float]:
    """
    Search nearby seeds and keep the most balanced split.

    The search is deterministic from base_seed.
    """
    volumes = per_volume["volume"].tolist()
    features_by_volume = per_volume.set_index("volume")
    rng = np.random.default_rng(base_seed)

    candidates = [base_seed]
    if seed_search_trials > 1:
        extra = rng.choice(1_000_000, size=seed_search_trials - 1, replace=False).tolist()
        candidates.extend(int(x) for x in extra)

    best_score = float("inf")
    best_seed = base_seed
    best_split: Tuple[set[int], set[int], set[int]] | None = None

    for seed in candidates:
        train_vols, val_vols, test_vols = _split_volumes(
            volumes=volumes,
            labels=labels,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
            random_seed=seed,
        )
        train_f = features_by_volume.loc[list(train_vols)]
        val_f = features_by_volume.loc[list(val_vols)]
        test_f = features_by_volume.loc[list(test_vols)]

        score = _fairness_score(train_f, val_f, test_f)
        if score < best_score:
            best_score = score
            best_seed = seed
            best_split = (train_vols, val_vols, test_vols)

    if best_split is None:
        raise RuntimeError("Failed to build any split candidate.")
    return best_split[0], best_split[1], best_split[2], best_seed, best_score


def create_brats2020_stratified_splits(
    metadata_csv: Path,
    output_dir: Path,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_seed: int = 42,
    seed_search_trials: int = 200,
    min_slice: int = 40,
    max_slice: int = 115,
) -> Dict[str, int]:
    """Create stratified split CSVs for BraTS2020."""
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-8:
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0")

    df = pd.read_csv(metadata_csv)
    required_cols = {
        "slice_path",
        "target",
        "volume",
        "slice",
        "label0_pxl_cnt",
        "label1_pxl_cnt",
        "label2_pxl_cnt",
        "background_ratio",
    }
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        raise ValueError(f"Missing required columns in metadata CSV: {sorted(missing_cols)}")

    # Keep only middle-brain region used by current project split policy.
    filtered = df[(df["slice"] >= min_slice) & (df["slice"] <= max_slice)].copy()
    if filtered.empty:
        raise ValueError("No rows left after slice filtering.")

    per_volume = _build_volume_features(filtered)
    labels = _build_stratify_labels(per_volume)
    train_vols, val_vols, test_vols, best_seed, best_score = _pick_best_split_by_seed(
        filtered_df=filtered,
        per_volume=per_volume,
        labels=labels,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        base_seed=random_seed,
        seed_search_trials=max(1, int(seed_search_trials)),
    )

    split_map = {
        "train": set(train_vols),
        "val": set(val_vols),
        "test": set(test_vols),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    split_stats: Dict[str, int] = {}

    split_dfs: Dict[str, pd.DataFrame] = {}
    for split_name, split_volumes in split_map.items():
        split_df = filtered[filtered["volume"].isin(split_volumes)].copy()
        split_df = split_df.sort_values(["volume", "slice"]).reset_index(drop=True)
        split_dfs[split_name] = split_df
        split_df.to_csv(output_dir / f"{split_name}_stratified.csv", index=False)
        split_stats[f"{split_name}_rows"] = len(split_df)
        split_stats[f"{split_name}_volumes"] = len(split_volumes)

    # Leakage check
    overlap_train_val = len(split_map["train"] & split_map["val"])
    overlap_train_test = len(split_map["train"] & split_map["test"])
    overlap_val_test = len(split_map["val"] & split_map["test"])
    if overlap_train_val or overlap_train_test or overlap_val_test:
        raise RuntimeError("Volume leakage detected across splits.")

    print("Generated BraTS2020 stratified splits")
    print(f"seed_search_trials={seed_search_trials}, selected_seed={best_seed}, score={best_score:.4f}")
    print("-" * 88)
    for name in ("train", "val", "test"):
        _print_split_stats(name, split_dfs[name])
    print("-" * 88)
    print(
        "overlap(train,val/test,val-test)="
        f"{overlap_train_val}/{overlap_train_test}/{overlap_val_test}"
    )

    return split_stats


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create BraTS2020 stratified splits.")
    parser.add_argument(
        "--metadata_csv",
        type=Path,
        default=Path("datasets/brats2020/BraTS20 Training Metadata.csv"),
        help="Path to BraTS metadata CSV.",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("datasets/brats2020"),
        help="Directory for output split CSVs.",
    )
    parser.add_argument("--train_ratio", type=float, default=0.7)
    parser.add_argument("--val_ratio", type=float, default=0.15)
    parser.add_argument("--test_ratio", type=float, default=0.15)
    parser.add_argument("--random_seed", type=int, default=42)
    parser.add_argument(
        "--seed_search_trials",
        type=int,
        default=200,
        help="Number of candidate seeds to try; best split is selected automatically.",
    )
    parser.add_argument("--min_slice", type=int, default=40)
    parser.add_argument("--max_slice", type=int, default=115)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    create_brats2020_stratified_splits(
        metadata_csv=args.metadata_csv,
        output_dir=args.output_dir,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        random_seed=args.random_seed,
        seed_search_trials=args.seed_search_trials,
        min_slice=args.min_slice,
        max_slice=args.max_slice,
    )


if __name__ == "__main__":
    main()
