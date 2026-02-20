#!/usr/bin/env python3
"""
SHAM Alpha Optimization Pipeline

Finds optimal alpha parameter for SHAM by maximizing IoU on test images.
Uses config-based approach for dataset and model specification.

Usage:
    python src/pipelines/optimize_alpha.py \\
        --dataset_config configs/datasets/brain_stroke.yaml \\
        --model_config configs/model.yaml \\
        --num_images 50 \\
        --num_alphas 21
"""

import sys
import argparse
import random
from pathlib import Path
import json
import numpy as np
import pandas as pd
import h5py
import cv2
import torch
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tqdm import tqdm
from sklearn.model_selection import train_test_split

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.core.model import load_model, get_target_layer
from src.core.data_loader import StrokeCTDataset
from src.core.sham import create_sham_explainer, calculate_raw_heatmaps, calculate_sham
from src.metrics.iou import calculate_iou, load_ground_truth_mask
from src.utils.io_utils import load_config, save_json, save_text, create_output_directory
from src.utils.preprocessing import get_default_transforms


def _normalize_to_uint8(image_2d: np.ndarray) -> np.ndarray:
    """Per-slice min-max normalization to uint8 [0, 255]."""
    image_2d = image_2d.astype(np.float32)
    min_val = float(image_2d.min())
    max_val = float(image_2d.max())
    if max_val > min_val:
        image_2d = (image_2d - min_val) / (max_val - min_val)
    else:
        image_2d = np.zeros_like(image_2d, dtype=np.float32)
    return (image_2d * 255.0).clip(0, 255).astype(np.uint8)


def _load_brats_image_rgb_from_h5(h5_path: str, use_channel: int = 1) -> np.ndarray:
    """Load BraTS MRI slice from HDF5 and convert selected channel to RGB image."""
    with h5py.File(h5_path, "r") as f:
        image_4ch = f["image"][:]  # (H, W, 4)
    if image_4ch.ndim != 3 or use_channel >= image_4ch.shape[2]:
        raise ValueError(f"Invalid image shape {image_4ch.shape} or channel index {use_channel}: {h5_path}")
    gray = _normalize_to_uint8(image_4ch[:, :, use_channel])
    return np.stack([gray, gray, gray], axis=-1)


def _load_brats_mask_from_h5(h5_path: str, target_size: tuple[int, int] = (224, 224)) -> np.ndarray | None:
    """Load BraTS lesion mask from HDF5 and convert to binary mask in [0,1]."""
    try:
        with h5py.File(h5_path, "r") as f:
            mask_3ch = f["mask"][:]  # (H, W, 3)
        if mask_3ch.ndim != 3:
            return None
        binary_mask = (mask_3ch.sum(axis=2) > 0).astype(np.float32)
        if binary_mask.shape != target_size:
            binary_mask = cv2.resize(
                binary_mask, (target_size[1], target_size[0]), interpolation=cv2.INTER_NEAREST
            )
        return binary_mask
    except Exception as exc:
        print(f"[WARNING] Failed loading BraTS mask from {h5_path}: {exc}")
        return None


def _parse_brisc_seg_class_token(image_path: Path) -> str:
    """Extract BRISC class token from filename (e.g., gl/me/pi/nt)."""
    parts = image_path.stem.split('_')
    if len(parts) < 6:
        raise ValueError(f"Unexpected BRISC filename format: {image_path.name}")
    return parts[3]


def _sample_brisc_files_stratified(files: list[Path], num_images: int, seed: int) -> list[Path]:
    """Sample BRISC files with class-token stratification for fair class coverage."""
    if len(files) <= num_images:
        return files

    class_tokens = [_parse_brisc_seg_class_token(p) for p in files]
    _, sampled = train_test_split(
        files,
        test_size=num_images,
        random_state=seed,
        stratify=class_tokens,
    )
    return sorted(sampled)


def _sample_exact_pairs(pairs: list[tuple[str, str]], num_images: int, seed: int, context: str) -> list[tuple[str, str]]:
    """Sample exactly num_images pairs or raise a descriptive error."""
    if len(pairs) < num_images:
        raise RuntimeError(
            f"Requested num_images={num_images}, but only {len(pairs)} eligible samples are available in {context}."
        )
    rng = random.Random(seed)
    return rng.sample(pairs, num_images)


def _collect_samples(dataset_name: str, dataset_config: dict, args) -> tuple[list[str], list[str], str]:
    """
    Collect image paths and mask paths for the requested split.

    Returns:
        (image_paths, mask_paths, split_description)
    """
    image_paths = []
    mask_paths = []

    if dataset_name == 'brisc2025':
        seg_path = Path(dataset_config['segmentation_path'])
        split = args.split

        if split == 'test':
            images_dir = seg_path / 'test' / 'images'
            masks_dir = seg_path / 'test' / 'masks'
            candidate_files = sorted(images_dir.glob('*.jpg'))
        else:
            train_images_dir = seg_path / 'train' / 'images'
            train_masks_dir = seg_path / 'train' / 'masks'
            all_train_files = sorted(train_images_dir.glob('*.jpg'))
            class_tokens = [_parse_brisc_seg_class_token(p) for p in all_train_files]
            val_ratio = float(dataset_config.get('val_split', 0.2))
            _, val_files = train_test_split(
                all_train_files,
                test_size=val_ratio,
                random_state=args.seed,
                stratify=class_tokens,
            )
            candidate_files = sorted(val_files)
            masks_dir = train_masks_dir

        # Keep tumor classes only for localization (exclude no_tumor/normal-like tokens).
        def _is_positive_brisc(path: Path) -> bool:
            token = _parse_brisc_seg_class_token(path).lower()
            return token in {'gl', 'me', 'pi'}

        positive_files = [p for p in candidate_files if _is_positive_brisc(p)]
        if len(positive_files) < args.num_images:
            raise RuntimeError(
                f"Requested num_images={args.num_images}, but only {len(positive_files)} "
                f"positive BRISC samples are available in {split} split."
            )

        selected_files = _sample_brisc_files_stratified(positive_files, args.num_images, args.seed)
        for img_path in selected_files:
            mask_path = masks_dir / f"{img_path.stem}.png"
            if mask_path.exists():
                image_paths.append(str(img_path))
                mask_paths.append(str(mask_path))
        if len(image_paths) != args.num_images:
            raise RuntimeError(
                f"Requested num_images={args.num_images}, but only {len(image_paths)} BRISC positive "
                f"samples have matching masks in {split} split."
            )
        return image_paths, mask_paths, f"BRISC2025 {split} (positive only)"

    if dataset_name == 'isles2022_stratified':
        from src.core.isles2022_loader import get_isles2022_stratified_dataloaders

        train_loader, val_loader, test_loader = get_isles2022_stratified_dataloaders(
            dataset_config_path=args.dataset_config,
            batch_size=1,
            num_workers=4,
        )
        selected_loader = {'val': val_loader, 'test': test_loader}[args.split]
        selected_dataset = selected_loader.dataset
        split_df = selected_dataset.df

        dataset_root = selected_dataset.dataset_root
        # Optimize/evaluate localization on positive samples only.
        pos_df = split_df[split_df['label'] == 1]
        available_pairs = []
        for _, row in pos_df.iterrows():
            img_path = dataset_root / row['image_path']
            mask_path = dataset_root / row['mask_path']
            if mask_path.exists():
                available_pairs.append((str(img_path), str(mask_path)))

        selected_pairs = _sample_exact_pairs(
            available_pairs,
            args.num_images,
            args.seed,
            f"ISLES2022 {args.split} split (positive with masks)"
        )
        for img_path, mask_path in selected_pairs:
            image_paths.append(img_path)
            mask_paths.append(mask_path)

        del train_loader
        return image_paths, mask_paths, f"ISLES2022 stratified {args.split}"

    if dataset_name == 'brats2020':
        data_root = Path(dataset_config['data_root'])
        hdf5_dir = data_root / dataset_config['hdf5_path']
        split_key = f"{args.split}_metadata"
        split_csv = data_root / dataset_config.get(split_key, f"{args.split}.csv")

        if not split_csv.exists():
            raise RuntimeError(f"BraTS split metadata not found: {split_csv}")
        split_df = pd.read_csv(split_csv)
        if 'target' not in split_df.columns:
            raise RuntimeError(f"BraTS split metadata missing 'target' column: {split_csv}")

        # Localization optimization should use lesion-positive samples only.
        pos_df = split_df[split_df['target'] == 1].copy()
        lesion_cols = {'label0_pxl_cnt', 'label1_pxl_cnt', 'label2_pxl_cnt'}
        if lesion_cols.issubset(set(pos_df.columns)):
            pos_df['tumor_pixels'] = (
                pos_df['label0_pxl_cnt'] + pos_df['label1_pxl_cnt'] + pos_df['label2_pxl_cnt']
            )
            pos_df = pos_df[pos_df['tumor_pixels'] > 0]

        available_pairs = []
        for _, row in pos_df.iterrows():
            h5_path = hdf5_dir / f"volume_{int(row['volume'])}_slice_{int(row['slice'])}.h5"
            if h5_path.exists():
                # Use same .h5 path for image and mask.
                available_pairs.append((str(h5_path), str(h5_path)))

        selected_pairs = _sample_exact_pairs(
            available_pairs,
            args.num_images,
            args.seed,
            f"BraTS2020 {args.split} split (positive with valid .h5)"
        )
        for img_path, mask_path in selected_pairs:
            image_paths.append(img_path)
            mask_paths.append(mask_path)
        return image_paths, mask_paths, f"BraTS2020 {args.split} (positive only)"

    if dataset_name == 'brain_stroke' and args.split == 'val':
        processed_root = Path(dataset_config['processed_data_path'])
        split_root = processed_root / 'val'
        masks_root = split_root / 'masks'
        candidate_pairs = []
        for class_name in ('Bleeding', 'Ischemia'):
            class_images_dir = split_root / class_name
            class_masks_dir = masks_root / class_name
            if not class_images_dir.exists() or not class_masks_dir.exists():
                continue
            for img_path in sorted(class_images_dir.glob('*.png')):
                mask_path = class_masks_dir / img_path.name
                if mask_path.exists():
                    candidate_pairs.append((str(img_path), str(mask_path)))

        selected_pairs = _sample_exact_pairs(
            candidate_pairs,
            args.num_images,
            args.seed,
            "Brain Stroke val split (lesion classes)"
        )
        for img_path, mask_path in selected_pairs:
            image_paths.append(img_path)
            mask_paths.append(mask_path)
        return image_paths, mask_paths, "Brain Stroke val (lesion only)"

    # brain_stroke test (fallback behavior compatible with existing script)
    test_data_path = Path(dataset_config['external_test_path'])
    images_dir = test_data_path / 'images'
    masks_dir = test_data_path / 'masks'
    candidate_pairs = []
    for img_path in sorted(images_dir.glob('*.png')):
        image_id = img_path.stem
        mask_path = masks_dir / f"{image_id}.png"
        if mask_path.exists():
            gt_mask = load_ground_truth_mask(str(mask_path))
            if gt_mask is not None and np.any(gt_mask > 0):
                candidate_pairs.append((str(img_path), str(mask_path)))

    selected_pairs = _sample_exact_pairs(
        candidate_pairs,
        args.num_images,
        args.seed,
        "Brain Stroke test split"
    )
    for img_path, mask_path in selected_pairs:
        image_paths.append(img_path)
        mask_paths.append(mask_path)

    return image_paths, mask_paths, "Brain Stroke test"


def main():
    parser = argparse.ArgumentParser(description='SHAM Alpha Optimization')
    parser.add_argument('--dataset_config', type=str, required=True,
                       help='Path to dataset config YAML')
    parser.add_argument('--model_config', type=str, required=True,
                       help='Path to model config YAML')
    parser.add_argument('--split', type=str, default='val', choices=['val', 'test'],
                       help='Data split for optimization/evaluation')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed for deterministic sampling/splitting')
    parser.add_argument('--num_images', type=int, default=50,
                       help='Number of stroke images to evaluate')
    parser.add_argument('--num_alphas', type=int, default=21,
                       help='Number of alpha values to test (0 to 1)')
    parser.add_argument('--output_dir', type=str, default=None,
                       help='Output directory (default: results/{dataset}/alpha_optimization)')
    
    args = parser.parse_args()
    
    # Load configs
    dataset_config = load_config(args.dataset_config)
    model_config = load_config(args.model_config)
    gamma_correction = float(model_config.get('sham', {}).get('gamma_correction', 1.0))
    if 'sham' not in model_config or 'gamma_correction' not in model_config.get('sham', {}):
        print("[INFO] model_config.sham.gamma_correction not found; using gamma=1.0")
    
    # Set output directory
    if args.output_dir is None:
        dataset_name = dataset_config['name']
        args.output_dir = f"results/{dataset_name}/sham_optimization/{args.split}"
    
    output_dir = create_output_directory(args.output_dir)
    
    print(f"\n{'='*80}")
    print(f"SHAM Alpha Optimization")
    print(f"{'='*80}\n")
    print(f"Dataset: {dataset_config['name']}")
    print(f"Model: {model_config['model_name']}")
    print(f"Output: {args.output_dir}\n")
    
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[INFO] Using device: {device}")
    
    # Load model
    print("\n[STEP 1] Loading model...")
    dataset_name = dataset_config['name']
    weights_path = model_config['weights'].get(f'{dataset_name}_best')
    
    if not weights_path:
        print(f"[WARNING] No specific weights found for {dataset_name}. Using current weights structure.")
    
    model = load_model(
        model_name=model_config['model_name'],
        num_classes=dataset_config['num_classes'],
        weights_path=weights_path,
        device=str(device)
    )
    
    target_layer = get_target_layer(model, model_config['model_name'])
    
    # Prepare data
    print(f"\n[STEP 2] Loading {args.split} data...")
    transform = get_default_transforms(image_size=224)
    test_images, test_mask_paths, split_desc = _collect_samples(dataset_name, dataset_config, args)
    print(f"[INFO] Loaded {len(test_images)} samples from {split_desc}")
            
    # Generic Dataset Wrapper
    from torch.utils.data import Dataset
    brats_use_channel = int(dataset_config.get('processing', {}).get('use_channel', 1))
    
    class GenericEvalDataset(Dataset):
        def __init__(self, image_paths, transforms, brats_channel=1):
            self.image_paths = image_paths
            self.transforms = transforms
            self.brats_channel = brats_channel
            
        def __len__(self):
            return len(self.image_paths)
            
        def __getitem__(self, idx):
            img_path = self.image_paths[idx]
            if str(img_path).lower().endswith('.h5'):
                image = _load_brats_image_rgb_from_h5(img_path, use_channel=self.brats_channel)
            else:
                image = cv2.imread(img_path, cv2.IMREAD_COLOR)
                if image is None:
                    raise ValueError(f"Failed to load image: {img_path}")
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            img_tensor = self.transforms(image)
            
            return img_tensor, 0
            
    test_dataset = GenericEvalDataset(test_images, transform, brats_channel=brats_use_channel)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=16)
    
    # Initialize SHAP explainer
    print("\n[STEP 3] Initializing SHAP explainer...")
    # Use a few test images as background
    background_data = torch.stack([test_dataset[i][0] for i in range(min(8, len(test_dataset)))])
    background_data = background_data.to(device)
    
    explainer = create_sham_explainer(model, background_data, device)
    
    # Define alpha range
    alphas_to_test = np.linspace(0, 1, args.num_alphas)
    print(f"[INFO] Testing {args.num_alphas} alpha values from 0.0 to 1.0")
    
    # Store results
    results = {float(alpha): [] for alpha in alphas_to_test}
    
    # Main optimization loop
    print(f"\n[STEP 4] Processing {len(test_images)} images...")
    
    # Define normal class index based on dataset
    if dataset_name == 'brisc2025':
        normal_class = 3 # no_tumor
    else:
        normal_class = 0 # Normal (brain_stroke)
        
    print(f"[INFO] Skipping class {normal_class} (Normal/No Tumor)")
    
    for idx, ((image_tensor, label), mask_path) in enumerate(tqdm(
        zip(test_loader, test_mask_paths),
        total=len(test_mask_paths),
        desc="Optimizing alpha"
    )):
        image_tensor = image_tensor.to(device)
        
        with torch.no_grad():
            outputs = model(image_tensor)
            probs = torch.softmax(outputs, dim=1)
            pred_class = probs.argmax(dim=1).item()
            
        # Load ground truth mask
        if dataset_name == 'brats2020':
            gt_mask = _load_brats_mask_from_h5(mask_path, target_size=(224, 224))
        else:
            gt_mask = load_ground_truth_mask(mask_path)
        if gt_mask is None:
            continue
        
        # Calculate raw heatmaps
        heatmap_gc, heatmap_s = calculate_raw_heatmaps(
            model, explainer, image_tensor, pred_class, target_layer, device
        )
        
        # Test all alpha values
        for alpha in alphas_to_test:
            # Combine with SHAM
            sham_heatmap = calculate_sham(
                heatmap_gc, heatmap_s,
                alpha=alpha,
                gamma=gamma_correction
            )
            
            # Calculate IoU
            iou_score = calculate_iou(sham_heatmap, gt_mask, threshold=0.4)
            results[float(alpha)].append(iou_score)
    
    # Analyze results
    print(f"\n[STEP 5] Analyzing results...")
    
    average_results = {}
    for alpha in alphas_to_test:
        scores = results[float(alpha)]
        if scores:
            average_results[float(alpha)] = {
                'mean': np.mean(scores),
                'std': np.std(scores),
                'count': len(scores)
            }
    
    # Find optimal alpha
    optimal_alpha = max(average_results, key=lambda k: average_results[k]['mean'])
    best_score = average_results[optimal_alpha]['mean']
    
    print(f"\n{'='*80}")
    print(f"Optimization Results")
    print(f"{'='*80}\n")
    print(f"Optimal Alpha: {optimal_alpha:.2f}")
    print(f"Best Mean IoU: {best_score:.4f}")
    print(f"Images Processed: {average_results[optimal_alpha]['count']}\n")
    
    # Save results
    results_json = {
        'dataset': dataset_config['name'],
        'model': model_config['model_name'],
        'num_images': sum(len(v) for v in results.values()) // len(alphas_to_test),
        'optimal_alpha': float(optimal_alpha),
        'best_mean_iou': float(best_score),
        'alpha_results': {
            str(k): {
                'mean': float(v['mean']),
                'std': float(v['std']),
                'count': int(v['count'])
            } for k, v in average_results.items()
        }
    }
    
    save_json(results_json, output_dir / 'optimization_results.json')
    
    # Create visualization
    print("\n[STEP 6] Creating visualization...")
    
    alphas_sorted = sorted(average_results.keys())
    iou_means = [average_results[a]['mean'] for a in alphas_sorted]
    
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(alphas_sorted, iou_means, 'b-o', linewidth=2, markersize=8, label='Mean IoU')
    for x, y in zip(alphas_sorted, iou_means):
        ax.annotate(
            f"{y:.5f}",
            xy=(x, y),
            xytext=(0, 5),
            textcoords='offset points',
            ha='center',
            va='bottom',
            fontsize=8,
            color='black',
            alpha=0.9
        )
    ax.plot(optimal_alpha, best_score, 'r*', markersize=20, 
            label=f'Optimal α={optimal_alpha:.2f}')
    ax.axvline(x=0.0, color='green', linestyle='--', alpha=0.5, label='Pure SHAP')
    ax.axvline(x=1.0, color='orange', linestyle='--', alpha=0.5, label='Pure Grad-CAM')
    
    ax.set_xlabel('Alpha (α)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Mean IoU Score', fontsize=12, fontweight='bold')
    ax.set_title(f'SHAM Alpha Optimization - {dataset_config["name"]}', 
                fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=10)
    ax.set_xlim(-0.05, 1.05)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'optimization_plot.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"\n[INFO] All results saved to: {output_dir}\n")


if __name__ == '__main__':
    main()
