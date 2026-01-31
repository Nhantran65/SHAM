"""
IoU (Intersection over Union) Metric for XAI Evaluation

Measures the overlap between generated heatmap and ground truth mask.
"""

import numpy as np
import cv2
from typing import Optional
from pathlib import Path


def calculate_iou(
    heatmap: np.ndarray,
    ground_truth_mask: np.ndarray,
    threshold: float = 0.5
) -> float:
    """
    Compute IoU score between explanation heatmap and ground truth mask.
    
    Args:
        heatmap: Explanation heatmap (H, W)
        ground_truth_mask: Binary ground truth mask (H, W)
        threshold: Threshold to binarize the heatmap (default: 0.5)
        
    Returns:
        IoU score (float between 0 and 1)
    """
    # Normalize heatmap to [0, 1]
    hmap_min = heatmap.min()
    hmap_max = heatmap.max()
    
    if hmap_max - hmap_min > 1e-6:
        heatmap_normalized = (heatmap - hmap_min) / (hmap_max - hmap_min)
    else:
        # If constant, set to 1.0 if above threshold, else 0.0
        heatmap_normalized = np.ones_like(heatmap) if hmap_max >= threshold else np.zeros_like(heatmap)
    
    # Binarize at threshold
    heatmap_binary = (heatmap_normalized >= threshold).astype(np.uint8)
    
    # Ensure ground truth mask is binary
    gt_mask_binary = (ground_truth_mask > 0).astype(np.uint8)
    
    # Calculate IoU
    intersection = np.logical_and(heatmap_binary, gt_mask_binary).sum()
    union = np.logical_or(heatmap_binary, gt_mask_binary).sum()
    
    if union == 0:
        # Both empty - perfect match
        return 1.0 if intersection == 0 else 0.0
    
    return float(intersection / union)


def load_ground_truth_mask(mask_path: str, target_size: tuple = (224, 224)) -> Optional[np.ndarray]:
    """
    Load ground truth mask from file.
    
    Args:
        mask_path: Path to mask image
        target_size: Target size (height, width)
        
    Returns:
        Binary mask as numpy array or None if failed
    """
    try:
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            return None
        
        if mask.shape != target_size:
            mask = cv2.resize(mask, (target_size[1], target_size[0]), 
                            interpolation=cv2.INTER_NEAREST)
        
        # Normalize to [0, 1]
        mask = mask.astype(np.float32) / 255.0
        return mask
        
    except Exception as e:
        print(f"[WARNING] Error loading mask {mask_path}: {e}")
        return None


def evaluate_iou(
    heatmaps: list,
    mask_paths: list,
    thresholds: list = [0.3, 0.5, 0.7]
) -> dict:
    """
    Evaluate IoU for multiple heatmaps with different thresholds.
    
    Args:
        heatmaps: List of heatmaps
        mask_paths: List of paths to ground truth masks
        thresholds: List of binarization thresholds
        
    Returns:
        Dictionary with IoU results per threshold
    """
    results = {t: [] for t in thresholds}
    
    for heatmap, mask_path in zip(heatmaps, mask_paths):
        gt_mask = load_ground_truth_mask(mask_path)
        
        if gt_mask is None:
            continue
        
        for threshold in thresholds:
            iou_score = calculate_iou(heatmap, gt_mask, threshold)
            results[threshold].append(iou_score)
    
    # Calculate statistics
    summary = {}
    for threshold in thresholds:
        scores = results[threshold]
        if scores:
            summary[threshold] = {
                'mean': np.mean(scores),
                'std': np.std(scores),
                'min': np.min(scores),
                'max': np.max(scores),
                'count': len(scores)
            }
    
    return summary


__all__ = ['calculate_iou', 'load_ground_truth_mask', 'evaluate_iou']
