"""
SHAM: Shapley-Guided Hybrid Activation Mapping
Core module for stroke lesion localization in brain CT scans.
"""

__version__ = "2.0.0"
__author__ = "Your Name"

from .model import load_model, load_model_from_config, get_target_layer
from .sham import calculate_sham, calculate_gradcam, calculate_shap, create_sham_explainer
from .data_loader import get_dataloaders, StrokeCTDataset

__all__ = [
    'load_model',
    'load_model_from_config',
    'get_target_layer',
    'calculate_sham',
    'calculate_gradcam',
    'calculate_shap',
    'create_sham_explainer',
    'get_dataloaders',
    'StrokeCTDataset',
]
