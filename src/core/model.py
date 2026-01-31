"""
Model Loading and Initialization Module

Provides utilities for loading ConvNeXt_Base and other models
with proper configuration for stroke classification.
"""

from pathlib import Path
from typing import Optional, Dict
import yaml
import torch
import torch.nn as nn
import timm


def load_config(config_path: str) -> Dict:
    """
    Load configuration from YAML file.
    
    Args:
        config_path: Path to YAML config file
        
    Returns:
        Configuration dictionary
    """
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def load_model(
    model_name: str,
    num_classes: int = 3,
    pretrained: bool = False,
    weights_path: Optional[str] = None,
    device: str = 'cuda'
) -> nn.Module:
    """
    Load a model from timm library with optional pretrained weights.
    
    Args:
        model_name: Model architecture name (e.g., 'convnext_base')
        num_classes: Number of output classes
        pretrained: Whether to load ImageNet pretrained weights
        weights_path: Path to custom trained weights (.pth file)
        device: Device to load model on ('cuda' or 'cpu')
        
    Returns:
        Loaded PyTorch model
    """
    device = torch.device(device if torch.cuda.is_available() else 'cpu')
    print(f"[INFO] Loading model: {model_name}")
    print(f"[INFO] Using device: {device}")
    
    # Create model
    model = timm.create_model(
        model_name=model_name,
        pretrained=pretrained,
        num_classes=num_classes
    ).to(device)
    
    # Load custom weights if provided
    if weights_path:
        print(f"[INFO] Loading weights from: {weights_path}")
        state_dict = torch.load(weights_path, map_location=device)
        model.load_state_dict(state_dict)
        print(f"[INFO] Weights loaded successfully")
    
    model.eval()
    return model


def load_model_from_config(
    dataset_config_path: str,
    model_config_path: str,
    weights_key: str = 'brain_stroke_best',
    device: str = 'cuda'
) -> nn.Module:
    """
    Load model using configuration files.
    
    Args:
        dataset_config_path: Path to dataset config YAML
        model_config_path: Path to model config YAML
        weights_key: Key in model config for weights path
        device: Device to load on
        
    Returns:
        Loaded model
    """
    # Load configs
    dataset_config = load_config(dataset_config_path)
    model_config = load_config(model_config_path)
    
    # Extract parameters
    model_name = model_config['model_name']
    num_classes = dataset_config['num_classes']
    weights_path = model_config['weights'].get(weights_key)
    
    # Load model
    model = load_model(
        model_name=model_name,
        num_classes=num_classes,
        pretrained=False,
        weights_path=weights_path,
        device=device
    )
    
    return model


def get_target_layer(model: nn.Module, model_name: str):
    """
    Get the appropriate target layer for Grad-CAM.
    
    Args:
        model: PyTorch model
        model_name: Model architecture name
        
    Returns:
        Target layer for Grad-CAM
    """
    from .sham import get_target_layer_for_model
    return get_target_layer_for_model(model, model_name)


def count_parameters(model: nn.Module) -> int:
    """
    Count total trainable parameters in model.
    
    Args:
        model: PyTorch model
        
    Returns:
        Number of trainable parameters
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_model_info(model: nn.Module, model_name: str) -> Dict:
    """
    Get detailed information about the model.
    
    Args:
        model: PyTorch model
        model_name: Model name
        
    Returns:
        Dictionary with model info
    """
    info = {
        'model_name': model_name,
        'total_parameters': count_parameters(model),
        'device': next(model.parameters()).device,
        'is_training': model.training
    }
    return info


__all__ = [
    'load_model',
    'load_model_from_config',
    'load_config',
    'get_target_layer',
    'count_parameters',
    'get_model_info',
]
