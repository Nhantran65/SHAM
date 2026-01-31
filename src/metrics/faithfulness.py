"""
Faithfulness Correlation Metric

Measures correlation between attribution scores and drop in model probability
when pixels are masked.
"""

import numpy as np
from typing import Tuple
import torch
import torch.nn as nn
from scipy.stats import pearsonr


def faithfulness_correlation(
    model: nn.Module,
    image_tensor: torch.Tensor,
    heatmap: np.ndarray,
    target_class: int,
    num_samples: int = 100,
    mask_ratio: float = 0.2,
    baseline_value: float = 0.0,
    device: str = 'cuda'
) -> float:
    """
    Compute faithfulness correlation between heatmap and model behavior.
    
    Measures correlation between sum of attribution scores in masked regions
    and the drop in model probability.
    
    Args:
        model: PyTorch model
        image_tensor: Input image (1, C, H, W)
        heatmap: Attribution heatmap (H, W)
        target_class: Target class index
        num_samples: Number of random masks to test
        mask_ratio: Ratio of pixels to mask (0-1)
        baseline_value: Value to set masked pixels to
        device: Device to run on
        
    Returns:
        Pearson correlation coefficient
    """
    model.eval()
    device = torch.device(device)
    
    # Get original prediction
    with torch.no_grad():
        outputs = model(image_tensor)
        probs = torch.softmax(outputs, dim=1)
        original_prob = probs[0, target_class].item()
    
    attribution_sums = []
    prob_drops = []
    
    h, w = heatmap.shape
    num_pixels = h * w
    num_mask_pixels = int(num_pixels * mask_ratio)
    
    for _ in range(num_samples):
        # Create random mask
        mask_indices = np.random.choice(num_pixels, num_mask_pixels, replace=False)
        mask = np.zeros(num_pixels, dtype=bool)
        mask[mask_indices] = True
        mask_2d = mask.reshape(h, w)
        
        # Calculate sum of attribution in masked region
        attr_sum = heatmap[mask_2d].sum()
        attribution_sums.append(attr_sum)
        
        # Apply mask to image
        masked_image = image_tensor.clone()
        for c in range(3):
            channel_mask = torch.from_numpy(mask_2d).to(device)
            masked_image[0, c][channel_mask] = baseline_value
        
        # Get prediction for masked image
        with torch.no_grad():
            outputs = model(masked_image)
            probs = torch.softmax(outputs, dim=1)
            masked_prob = probs[0, target_class].item()
        
        prob_drop = original_prob - masked_prob
        prob_drops.append(prob_drop)
    
    # Calculate correlation
    if len(attribution_sums) > 1:
        correlation, _ = pearsonr(attribution_sums, prob_drops)
        return float(correlation)
    else:
        return 0.0


__all__ = ['faithfulness_correlation']
