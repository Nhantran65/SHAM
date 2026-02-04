"""
SHAM (Shapley-Guided Hybrid Activation Mapping) Core Module

This module implements the core SHAM algorithm for explainable stroke localization.
SHAM combines Grad-CAM and SHAP explanations using weighted non-linear combination.

Formula:
    H_SHAM = (α · H_GradCAM^norm + (1 - α) · H_SHAP^norm)^γ
    
Where:
    - α (alpha): Mixing parameter (0 to 1)
    - γ (gamma): Gamma correction factor (default: 0.9)
    - H^norm: Min-max normalized heatmap [0, 1]
"""

from typing import Tuple, Optional
import numpy as np
import torch
import torch.nn as nn
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
import shap


def calculate_gradcam(
    model: nn.Module,
    image_tensor: torch.Tensor,
    class_idx: int,
    target_layer,
    device: torch.device
) -> np.ndarray:
    """
    Compute Grad-CAM heatmap for a given input image and target class.
    
    Args:
        model: PyTorch model
        image_tensor: Input image tensor of shape (1, 3, 224, 224)
        class_idx: Target class index
        target_layer: Target convolutional layer for Grad-CAM
        device: Device to run on (cuda/cpu)
        
    Returns:
        Grad-CAM heatmap as (224, 224) numpy array
    """
    model.eval()
    
    try:
        cam = GradCAM(model=model, target_layers=[target_layer])
        targets = [ClassifierOutputTarget(class_idx)]
        
        with torch.enable_grad():
            grayscale_cam = cam(input_tensor=image_tensor, targets=targets)
        
        heatmap = grayscale_cam[0, :].astype(np.float32)
        return heatmap
        
    except Exception as e:
        print(f"[WARNING] Grad-CAM computation failed: {e}")
        return np.zeros((224, 224), dtype=np.float32)


def calculate_shap(
    explainer,
    image_tensor: torch.Tensor,
    class_idx: int,
    device: torch.device
) -> np.ndarray:
    """
    Compute SHAP heatmap for a given input image and target class.
    
    Args:
        explainer: Pre-initialized SHAP GradientExplainer
        image_tensor: Input image tensor of shape (1, 3, 224, 224)
        class_idx: Target class index
        device: Device to run on (cuda/cpu)
        
    Returns:
        SHAP heatmap as (224, 224) numpy array
    """
    try:
        with torch.enable_grad():
            input_for_shap = image_tensor.clone().detach().requires_grad_(True).to(device)
            shap_values = explainer.shap_values(input_for_shap)
        
        # Extract for target class and average across channels
        # Handle both list (one per class) and array returns
        if isinstance(shap_values, list):
            # shap_values[class_idx] is usually array of shape (batch, C, H, W) or (batch, H, W, C)
            if class_idx >= len(shap_values):
                print(f"[ERROR] SHAP returned {len(shap_values)} classes, but requested index {class_idx}")
                return np.zeros((224, 224), dtype=np.float32)
            shap_for_class = shap_values[class_idx][0] # First sample in batch
            
            # Handle channel averaging if needed
            if shap_for_class.ndim == 3:
                # Determine channel dim (usually min dim or 3/1)
                if shap_for_class.shape[0] in [1, 3]: # (C, H, W)
                    heatmap = np.mean(shap_for_class, axis=0)
                else: # (H, W, C)
                    heatmap = np.mean(shap_for_class, axis=2)
            else:
                heatmap = shap_for_class

        else:
            # shap_values is array. 
            # Common shape for image inputs: (batch, channels, H, W, classes)
            if shap_values.ndim == 5:
                # Assuming (Batch, Channels, H, W, Classes) based on error (1, 3, 224, 224, 4)
                if class_idx >= shap_values.shape[4]:
                    print(f"[ERROR] SHAP array shape {shap_values.shape}, requested index {class_idx} (axis 4)")
                    return np.zeros((224, 224), dtype=np.float32)
                    
                shap_for_class = shap_values[0, :, :, :, class_idx] # (C, H, W)
                heatmap = np.mean(shap_for_class, axis=0) # Average over channels
                
            else:
                 # Fallback/Legacy handling
                 if len(shap_values.shape) >= 2 and class_idx >= shap_values.shape[1]: 
                      print(f"[ERROR] SHAP array shape {shap_values.shape}, requested index {class_idx} (axis 1)")
                      return np.zeros((224, 224), dtype=np.float32)
                 shap_for_class = shap_values[0, class_idx]
                 if shap_for_class.ndim == 3:
                    heatmap = np.mean(shap_for_class, axis=2)
                 else:
                    heatmap = shap_for_class
        
        return heatmap
        
    except Exception as e:
        print(f"[WARNING] SHAP computation failed: {e}")
        return np.zeros((224, 224), dtype=np.float32)


def calculate_raw_heatmaps(
    model: nn.Module,
    explainer,
    image_tensor: torch.Tensor,
    class_idx: int,
    target_layer,
    device: torch.device
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute both Grad-CAM and SHAP heatmaps in a single call.
    
    Args:
        model: PyTorch model
        explainer: Pre-initialized SHAP explainer
        image_tensor: Input image tensor of shape (1, 3, 224, 224)
        class_idx: Target class index
        target_layer: Target layer for Grad-CAM
        device: Device to run on
        
    Returns:
        Tuple of (gradcam_heatmap, shap_heatmap) both as (224, 224) numpy arrays
    """
    heatmap_gc = calculate_gradcam(model, image_tensor, class_idx, target_layer, device)
    heatmap_s = calculate_shap(explainer, image_tensor, class_idx, device)
    
    return heatmap_gc, heatmap_s


def normalize_heatmap(heatmap: np.ndarray, keep_positive_only: bool = False) -> np.ndarray:
    """
    Normalize heatmap to [0, 1] range using min-max normalization.
    
    Args:
        heatmap: Input heatmap
        keep_positive_only: If True, clip negative values to 0 before normalization
        
    Returns:
        Normalized heatmap
    """
    if keep_positive_only:
        heatmap = np.maximum(heatmap, 0)
    
    hmap_min = heatmap.min()
    hmap_max = heatmap.max()
    
    if hmap_max - hmap_min > 1e-6:
        return (heatmap - hmap_min) / (hmap_max - hmap_min)
    else:
        return np.zeros_like(heatmap)


def calculate_sham(
    heatmap_gradcam: np.ndarray,
    heatmap_shap: np.ndarray,
    alpha: float = 0.7,
    gamma: float = 0.9,
    denoise_threshold: float = 0.1
) -> np.ndarray:
    """
    Combine Grad-CAM and SHAP heatmaps using SHAM algorithm.
    
    SHAM Formula:
        H_SHAM = (α · H_GradCAM^norm + (1 - α) · H_SHAP^norm)^γ
    
    Args:
        heatmap_gradcam: Grad-CAM heatmap (224, 224)
        heatmap_shap: SHAP heatmap (224, 224)
        alpha: Mixing parameter (0 to 1)
               - alpha=1.0: Pure Grad-CAM
               - alpha=0.0: Pure SHAP
               - alpha=0.5: Equal mix
        gamma: Gamma correction factor (default: 0.9)
               - Helps expand coverage for diffuse lesions
        denoise_threshold: Threshold for denoising (0.0-1.0)
                          - Values below threshold * max are set to 0
        
    Returns:
        Combined SHAM heatmap (224, 224)
    """
    # Normalize Grad-CAM to [0, 1]
    heatmap_gc_norm = normalize_heatmap(heatmap_gradcam, keep_positive_only=False)
    
    # Extract positive SHAP values and normalize
    heatmap_s_norm = normalize_heatmap(heatmap_shap, keep_positive_only=True)
    
    # Weighted combination: alpha * Grad-CAM + (1-alpha) * SHAP
    combined_heatmap = alpha * heatmap_gc_norm + (1 - alpha) * heatmap_s_norm
    
    # Apply gamma correction
    combined_heatmap = np.power(combined_heatmap, gamma)
    
    # Apply denoising (remove low-intensity noise)
    if denoise_threshold > 0:
        threshold = denoise_threshold * combined_heatmap.max()
        combined_heatmap[combined_heatmap < threshold] = 0
    
    return combined_heatmap.astype(np.float32)


def create_sham_explainer(
    model: nn.Module,
    background_data: torch.Tensor,
    device: torch.device
) -> shap.GradientExplainer:
    """
    Create a SHAP GradientExplainer for SHAM computation.
    
    Args:
        model: PyTorch model
        background_data: Background dataset for SHAP (typically 16-32 samples)
        device: Device to run on
        
    Returns:
        Initialized SHAP explainer
    """
    print("[INFO] Creating SHAP GradientExplainer...")
    
    try:
        explainer = shap.GradientExplainer(model=model, data=background_data)
        print("[INFO] SHAP explainer initialized successfully")
        return explainer
        
    except RuntimeError as e:
        print(f"[ERROR] SHAP initialization failed on GPU: {e}")
        print("[INFO] Retrying with CPU background data...")
        background_data_cpu = background_data.cpu()
        explainer = shap.GradientExplainer(model=model, data=background_data_cpu)
        print("[INFO] SHAP explainer initialized with CPU background")
        return explainer


def get_target_layer_for_model(model: nn.Module, model_name: str):
    """
    Get the appropriate target layer for Grad-CAM based on model architecture.
    
    Args:
        model: PyTorch model
        model_name: Name of the model architecture
        
    Returns:
        Target layer for Grad-CAM
    """
    model_name_lower = model_name.lower()
    
    # ConvNeXt models
    if 'convnext' in model_name_lower:
        return model.stages[-1].blocks[-1]
    
    # ResNet models
    elif 'resnet' in model_name_lower:
        return model.layer4[-1]
    
    # DenseNet models
    elif 'densenet' in model_name_lower:
        return model.features[-1]
    
    # EfficientNet models
    elif 'efficientnet' in model_name_lower:
        return model.conv_head
    
    # Vision Transformer models
    elif 'vit' in model_name_lower or 'swin' in model_name_lower:
        # ViT/Swin don't have traditional conv layers
        # Use the last normalization layer before the head
        return model.norm
    
    # RegNet models
    elif 'regnet' in model_name_lower:
        return model.s4.b3
    
    # Inception models
    elif 'inception' in model_name_lower:
        return model.Mixed_7c
    
    # Default: try to get last convolutional layer
    else:
        print(f"[WARNING] Unknown model architecture: {model_name}")
        print("[WARNING] Attempting to use last module of the model")
        return list(model.modules())[-2]


# Expose main functions
__all__ = [
    'calculate_gradcam',
    'calculate_shap',
    'calculate_raw_heatmaps',
    'calculate_sham',
    'normalize_heatmap',
    'create_sham_explainer',
    'get_target_layer_for_model',
]
