"""
Image preprocessing utilities

Provides functions for image preprocessing and augmentation.
"""

import cv2
import numpy as np
from pathlib import Path
import torchvision.transforms as transforms


def preprocess_image(
    image_path: str,
    target_size: tuple = (224, 224),
    normalize: bool = True
) -> np.ndarray:
    """
    Load and preprocess an image.
    
    Args:
        image_path: Path to image file
        target_size: Target size (height, width)
        normalize: Whether to apply ImageNet normalization
        
    Returns:
        Preprocessed image tensor
    """
    # Load image
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    
    if image is None:
        raise ValueError(f"Failed to load image: {image_path}")
    
    # Convert to RGB
    image_rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    
    # Resize
    if image_rgb.shape[:2] != target_size:
        image_rgb = cv2.resize(image_rgb, (target_size[1], target_size[0]))
    
    # Convert to float [0, 1]
    image_float = image_rgb.astype(np.float32) / 255.0
    
    # Apply normalization if requested
    if normalize:
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
        image_tensor = transform(image_float)
    else:
        # Just convert to tensor
        image_tensor = transforms.ToTensor()(image_float)
    
    return image_tensor


def get_default_transforms(image_size: int = 224, for_training: bool = False):
    """
    Get default transforms for image preprocessing.
    
    Args:
        image_size: Target image size
        for_training: Whether to include augmentation (not used in current setup)
        
    Returns:
        torchvision.transforms.Compose object
    """
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])
    
    return transform


__all__ = [
    'preprocess_image',
    'get_default_transforms',
]
