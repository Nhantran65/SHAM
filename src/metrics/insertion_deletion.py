"""
Insertion & Deletion AUC Metrics

Measures how model prediction changes as pixels are added or removed
based on their importance ranking.
"""

import numpy as np
import torch
import torch.nn as nn
from typing import Tuple


def insertion_deletion_auc(
    model: nn.Module,
    image_tensor: torch.Tensor,
    heatmap: np.ndarray,
    target_class: int,
    num_steps: int = 50,
    baseline_value: float = 0.0,
    device: str = 'cuda'
) -> Tuple[float, float]:
    """
    Compute Insertion AUC and Deletion AUC scores.
    
    Args:
        model: PyTorch model
        image_tensor: Input image (1, C, H, W)
        heatmap: Attribution heatmap (H, W)
        target_class: Target class index
        num_steps: Number of steps for curve (default: 50)
        baseline_value: Baseline pixel value (default: 0.0)
        device: Device to run on
        
    Returns:
        Tuple of (insertion_auc, deletion_auc)
    """
    model.eval()
    device = torch.device(device)
    
    h, w = heatmap.shape
    num_pixels = h * w
    
    # Get pixel indices sorted by importance (descending)
    flat_heatmap = heatmap.flatten()
    sorted_indices = np.argsort(flat_heatmap)[::-1]  # Descending order
    
    # Calculate how many pixels to process per step
    pixels_per_step = max(1, num_pixels // num_steps)
    
    # Insertion curve: start with baseline, add important pixels
    insertion_probs = []
    baseline_image = torch.ones_like(image_tensor) * baseline_value
    current_image = baseline_image.clone()
    
    for step in range(num_steps + 1):
        num_pixels_to_add = min(step * pixels_per_step, num_pixels)
        
        if num_pixels_to_add > 0:
            pixels_to_add = sorted_indices[:num_pixels_to_add]
            
            for idx in pixels_to_add:
                y = idx // w
                x = idx % w
                for c in range(3):
                    current_image[0, c, y, x] = image_tensor[0, c, y, x]
        
        # Get prediction
        with torch.no_grad():
            outputs = model(current_image)
            probs = torch.softmax(outputs, dim=1)
            prob = probs[0, target_class].item()
            insertion_probs.append(prob)
    
    # Deletion curve: start with original, remove important pixels
    deletion_probs = []
    current_image = image_tensor.clone()
    
    for step in range(num_steps + 1):
        num_pixels_to_remove = min(step * pixels_per_step, num_pixels)
        
        if num_pixels_to_remove > 0:
            pixels_to_remove = sorted_indices[:num_pixels_to_remove]
            
            for idx in pixels_to_remove:
                y = idx // w
                x = idx % w
                for c in range(3):
                    current_image[0, c, y, x] = baseline_value
        
        # Get prediction
        with torch.no_grad():
            outputs = model(current_image)
            probs = torch.softmax(outputs, dim=1)
            prob = probs[0, target_class].item()
            deletion_probs.append(prob)
    
    # Calculate AUC using trapezoidal rule
    insertion_auc = np.trapz(insertion_probs, dx=1.0 / num_steps)
    deletion_auc = np.trapz(deletion_probs, dx=1.0 / num_steps)
    
    return float(insertion_auc), float(deletion_auc)


__all__ = ['insertion_deletion_auc']
