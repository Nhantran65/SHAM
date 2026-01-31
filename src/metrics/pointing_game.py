"""
Pointing Game Metric for XAI Evaluation

Evaluates whether the max activation pixel falls within the target lesion area.
"""

import numpy as np
from typing import Tuple, List
import cv2


def pointing_game_evaluation(
    heatmap: np.ndarray,
    ground_truth_mask: np.ndarray,
    tolerance_radius: int = 0
) -> bool:
    """
    Check if the maximum activation point falls within the ground truth region.
    
    Args:
        heatmap: Explanation heatmap (H, W)
        ground_truth_mask: Binary ground truth mask (H, W)
        tolerance_radius: Pixel tolerance radius (default: 0 for exact match)
        
    Returns:
        True if hit, False otherwise
    """
    # Find max activation point
    max_idx = np.unravel_index(np.argmax(heatmap), heatmap.shape)
    y_max, x_max = max_idx
    
    # Ensure ground truth is binary
    gt_binary = (ground_truth_mask > 0).astype(np.uint8)
    
    # Check with tolerance radius
    if tolerance_radius == 0:
        # Exact hit
        return bool(gt_binary[y_max, x_max])
    else:
        # Check within radius
        h, w = gt_binary.shape
        y_min = max(0, y_max - tolerance_radius)
        y_max_bound = min(h, y_max + tolerance_radius + 1)
        x_min = max(0, x_max - tolerance_radius)
        x_max_bound = min(w, x_max + tolerance_radius + 1)
        
        region = gt_binary[y_min:y_max_bound, x_min:x_max_bound]
        return bool(region.sum() > 0)


def evaluate_pointing_game_batch(
    heatmaps: List[np.ndarray],
    masks: List[np.ndarray],
    tolerance_radii: List[int] = [0, 5, 10, 20]
) -> dict:
    """
    Evaluate pointing game metric for multiple samples with different tolerance radii.
    
    Args:
        heatmaps: List of heatmaps
        masks: List of ground truth masks
        tolerance_radii: List of tolerance radii to test
        
    Returns:
        Dictionary with hit rates for each tolerance radius
    """
    results = {r: [] for r in tolerance_radii}
    
    for heatmap, mask in zip(heatmaps, masks):
        for radius in tolerance_radii:
            hit = pointing_game_evaluation(heatmap, mask, radius)
            results[radius].append(int(hit))
    
    # Calculate hit rates
    summary = {}
    for radius in tolerance_radii:
        hits = results[radius]
        if hits:
            summary[radius] = {
                'hit_rate': np.mean(hits),
                'hits': sum(hits),
                'total': len(hits)
            }
    
    return summary


def get_max_activation_point(heatmap: np.ndarray) -> Tuple[int, int]:
    """
    Get coordinates of maximum activation in heatmap.
    
    Args:
        heatmap: Heatmap array
        
    Returns:
        Tuple of (y, x) coordinates
    """
    max_idx = np.unravel_index(np.argmax(heatmap), heatmap.shape)
    return max_idx


__all__ = [
    'pointing_game_evaluation',
    'evaluate_pointing_game_batch',
    'get_max_activation_point'
]
