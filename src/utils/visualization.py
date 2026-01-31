"""
Visualization utilities for SHAM heatmaps

Provides functions for creating overlay visualizations and composite images.
"""

import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Optional, Tuple
from pytorch_grad_cam.utils.image import show_cam_on_image


def create_heatmap_overlay(
    image: np.ndarray,
    heatmap: np.ndarray,
    colormap: int = cv2.COLORMAP_JET,
    alpha: float = 0.4
) -> np.ndarray:
    """
    Create overlay of heatmap on image.
    
    Args:
        image: Original image (H, W, 3) in [0, 1] range
        heatmap: Heatmap (H, W) in [0, 1] range
        colormap: OpenCV colormap (default: COLORMAP_JET)
        alpha: Transparency of heatmap overlay (default: 0.4)
        
    Returns:
        Overlay image (H, W, 3) in [0, 255] range
    """
    # Ensure heatmap is in [0, 1]
    hmap_min = heatmap.min()
    hmap_max = heatmap.max()
    if hmap_max - hmap_min > 1e-6:
        heatmap_norm = (heatmap - hmap_min) / (hmap_max - hmap_min)
    else:
        heatmap_norm = np.zeros_like(heatmap)
    
    # Convert to uint8 for colormap
    heatmap_uint8 = (heatmap_norm * 255).astype(np.uint8)
    heatmap_colored = cv2.applyColorMap(heatmap_uint8, colormap)
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
    
    # Ensure image is in [0, 1]
    if image.max() > 1.0:
        image = image / 255.0
    
    # Create overlay
    overlay = (1 - alpha) * image + alpha * (heatmap_colored / 255.0)
    overlay = (overlay * 255).astype(np.uint8)
    
    return overlay


def save_composite_visualization(
    original_image: np.ndarray,
    gradcam_heatmap: np.ndarray,
    shap_heatmap: np.ndarray,
    sham_heatmap: np.ndarray,
    output_path: str,
    ground_truth_mask: Optional[np.ndarray] = None,
    overlay_image: Optional[np.ndarray] = None,
    iou_scores: Optional[dict] = None
):
    """
    Create and save composite visualization with multiple heatmaps.
    
    Args:
        original_image: Original image (H, W, 3) in [0, 1]
        gradcam_heatmap: Grad-CAM heatmap
        shap_heatmap: SHAP heatmap
        sham_heatmap: SHAM heatmap
        output_path: Path to save image
        ground_truth_mask: Optional GT mask
        overlay_image: Optional overlay image
        iou_scores: Optional dict with IoU scores
    """
    # Create overlays
    gc_overlay = create_heatmap_overlay(original_image, gradcam_heatmap)
    shap_overlay = create_heatmap_overlay(original_image, shap_heatmap)
    sham_overlay = create_heatmap_overlay(original_image, sham_heatmap)
    
    # Determine layout
    if ground_truth_mask is not None and overlay_image is not None:
        # 5-panel layout
        fig, axes = plt.subplots(1, 5, figsize=(20, 4))
        panels = [
            (original_image * 255).astype(np.uint8),
            overlay_image,
            gc_overlay,
            shap_overlay,
            sham_overlay
        ]
        titles = ['Original', 'Ground Truth', 'Grad-CAM', 'SHAP', 'SHAM']
        
        if iou_scores:
            titles[2] += f"\nIoU: {iou_scores.get('gradcam', 0):.3f}"
            titles[3] += f"\nIoU: {iou_scores.get('shap', 0):.3f}"
            titles[4] += f"\nIoU: {iou_scores.get('sham', 0):.3f}"
    else:
        # 4-panel layout
        fig, axes = plt.subplots(1, 4, figsize=(16, 4))
        panels = [
            (original_image * 255).astype(np.uint8),
            gc_overlay,
            shap_overlay,
            sham_overlay
        ]
        titles = ['Original', 'Grad-CAM', 'SHAP', 'SHAM']
    
    for ax, panel, title in zip(axes, panels, titles):
        ax.imshow(panel)
        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.axis('off')
    
    plt.tight_layout()
    
    # Save figure
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    
    print(f"[INFO] Saved visualization to: {output_path}")


def denormalize_image(image_tensor, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]) -> np.ndarray:
    """
    Denormalize image from ImageNet normalization.
    
    Args:
        image_tensor: Image tensor (C, H, W) or (1, C, H, W)
        mean: Mean values used for normalization
        std: Std values used for normalization
        
    Returns:
        Denormalized image (H, W, C) in [0, 1] range
    """
    if len(image_tensor.shape) == 4:
        image_tensor = image_tensor[0]  # Remove batch dimension
    
    # Move to CPU and convert to numpy
    image_np = image_tensor.cpu().numpy()
    
    # Denormalize
    mean = np.array(mean).reshape(3, 1, 1)
    std = np.array(std).reshape(3, 1, 1)
    image_np = image_np * std + mean
    
    # Clip to [0, 1]
    image_np = np.clip(image_np, 0, 1)
    
    # Transpose to (H, W, C)
    image_np = np.transpose(image_np, (1, 2, 0))
    
    return image_np


__all__ = [
    'create_heatmap_overlay',
    'save_composite_visualization',
    'denormalize_image',
]
