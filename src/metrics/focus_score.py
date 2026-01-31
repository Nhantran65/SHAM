"""
Focus Score Metric

Evaluates how well the explanation focuses on target class using mosaic images.
Creates a 2x2 mosaic of target (stroke) and non-target (normal) images.
"""

import numpy as np
from typing import Tuple, List


def calculate_focus_score(
    heatmap: np.ndarray,
    target_positions: List[Tuple[int, int]],
    mosaic_grid: Tuple[int, int] = (2, 2)
) -> float:
    """
    Calculate focus score on a mosaic image.
    
    Args:
        heatmap: Heatmap on mosaic image (H, W)
        target_positions: List of (row, col) positions of target patches
                         e.g., [(0, 0), (1, 1)] for top-left and bottom-right
        mosaic_grid: Grid size (rows, cols), default (2, 2)
        
    Returns:
        Focus score (0 to 1, higher is better)
    """
    h, w = heatmap.shape
    grid_h, grid_w = mosaic_grid
    
    patch_h = h // grid_h
    patch_w = w // grid_w
    
    target_sum = 0.0
    total_sum = heatmap.sum()
    
    if total_sum < 1e-6:
        return 0.0
    
    # Calculate sum in target patches
    for row, col in target_positions:
        y_start = row * patch_h
        y_end = (row + 1) * patch_h
        x_start = col * patch_w
        x_end = (col + 1) * patch_w
        
        patch = heatmap[y_start:y_end, x_start:x_end]
        target_sum += patch.sum()
    
    # Focus score = energy in target / total energy
    focus_score = target_sum / total_sum
    
    return float(focus_score)


def create_mosaic_image(
    images: List[np.ndarray],
    grid: Tuple[int, int] = (2, 2)
) -> np.ndarray:
    """
    Create a mosaic image from a list of images.
    
    Args:
        images: List of images (should be grid[0] * grid[1] images)
        grid: Grid size (rows, cols)
        
    Returns:
        Mosaic image
    """
    grid_h, grid_w = grid
    expected_num = grid_h * grid_w
    
    if len(images) != expected_num:
        raise ValueError(f"Expected {expected_num} images for {grid} grid, got {len(images)}")
    
    # Assume all images same size
    h, w = images[0].shape[:2]
    is_color = len(images[0].shape) == 3
    
    if is_color:
        c = images[0].shape[2]
        mosaic = np.zeros((h * grid_h, w * grid_w, c), dtype=images[0].dtype)
    else:
        mosaic = np.zeros((h * grid_h, w * grid_w), dtype=images[0].dtype)
    
    idx = 0
    for row in range(grid_h):
        for col in range(grid_w):
            y_start = row * h
            y_end = (row + 1) * h
            x_start = col * w
            x_end = (col + 1) * w
            
            mosaic[y_start:y_end, x_start:x_end] = images[idx]
            idx += 1
    
    return mosaic


def focus_score_evaluation(
    heatmaps: List[np.ndarray],
    target_positions_list: List[List[Tuple[int, int]]],
    grid: Tuple[int, int] = (2, 2)
) -> dict:
    """
    Evaluate focus score for multiple mosaic heatmaps.
    
    Args:
        heatmaps: List of mosaic heatmaps
        target_positions_list: List of target positions for each heatmap
        grid: Mosaic grid size
        
    Returns:
        Dictionary with statistics
    """
    scores = []
    
    for heatmap, target_pos in zip(heatmaps, target_positions_list):
        score = calculate_focus_score(heatmap, target_pos, grid)
        scores.append(score)
    
    if scores:
        return {
            'mean': np.mean(scores),
            'std': np.std(scores),
            'min': np.min(scores),
            'max': np.max(scores),
            'scores': scores
        }
    else:
        return {}


__all__ = [
    'calculate_focus_score',
    'create_mosaic_image',
    'focus_score_evaluation'
]
