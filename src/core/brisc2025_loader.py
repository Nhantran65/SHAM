"""
BRISC2025 DataLoader for Brain Tumor MRI Classification

This module provides dataset classes and dataloader functions specifically for the BRISC2025 dataset.
"""

import os
import cv2
import numpy as np
from pathlib import Path
from typing import Tuple, List, Dict
from sklearn.model_selection import train_test_split

import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
import yaml


class BrainTumorDataset(Dataset):
    """
    PyTorch Dataset class for loading BRISC2025 Brain Tumor MRI images.
    
    Handles RGB MRI images (.jpg format) with 4 classes:
    - Glioma
    - Meningioma  
    - Pituitary Tumor
    - No Tumor
    """
    
    def __init__(self, image_paths: List[str], labels: List[int], transform=None):
        """
        Initialize the dataset.
        
        Args:
            image_paths: List of paths to image files (.jpg)
            labels: List of class labels (0-3) corresponding to each image
            transform: Optional torchvision transforms to apply
        """
        self.image_paths = image_paths
        self.labels = np.array(labels)  # Store as numpy array for compatibility
        self.transform = transform
        
        assert len(image_paths) == len(labels), "Number of images and labels must match"
    
    def __len__(self) -> int:
        """Return the total number of samples in the dataset."""
        return len(self.image_paths)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        """
        Load and return a single sample.
        
        Args:
            idx: Index of the sample to load
            
        Returns:
            Tuple of (image_tensor, label)
        """
        image_path = self.image_paths[idx]
        label = self.labels[idx]
        
        # Load MRI image as RGB (already 3-channel)
        image = cv2.imread(image_path, cv2.IMREAD_COLOR)
        
        if image is None:
            raise ValueError(f"Failed to load image: {image_path}")
        
        # Convert BGR to RGB (OpenCV loads as BGR)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Apply transforms if provided
        if self.transform is not None:
            image = self.transform(image)
        else:
            image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
        
        return image, label


def get_brisc2025_dataloaders(
    dataset_config_path: str,
    batch_size: int = 32,
    num_workers: int = 4,
    val_split: float = 0.2,
    random_state: int = 42
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create and return train, validation, and test dataloaders for BRISC2025 dataset.
    
    Dataset structure:
    - classification_task/train/{glioma, meningioma, pituitary, no_tumor}/
    - classification_task/test/{glioma, meningioma, pituitary, no_tumor}/
    
    Args:
        dataset_config_path: Path to BRISC2025 YAML config file
        batch_size: Batch size for dataloaders
        num_workers: Number of workers for data loading
        val_split: Fraction of training data to use for validation (default: 0.2)
        random_state: Random seed for reproducible train/val split
        
    Returns:
        Tuple of (train_loader, val_loader, test_loader)
    """
    
    # Load config
    with open(dataset_config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    classification_path = Path(config['classification_path'])
    class_mapping = config['class_mapping']
    image_size = config.get('image_size', 224)
    
    # Define transforms
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=config['normalization']['mean'],
            std=config['normalization']['std']
        )
    ])
    
    print(f"\n[BRISC2025 LOADER] Loading dataset from: {classification_path}")
    print(f"[BRISC2025 LOADER] Classes: {list(class_mapping.keys())}")
    
    # ================================================================================
    # Load Training Data (from classification_task/train/)
    # ================================================================================
    
    train_path = classification_path / 'train'
    train_images = []
    train_labels = []
    
    print(f"\n[BRISC2025 LOADER] Loading Training Data:")
    for class_name, label in class_mapping.items():
        class_dir = train_path / class_name
        if class_dir.exists():
            class_images = sorted(class_dir.glob('*.jpg'))
            train_images.extend([str(img) for img in class_images])
            train_labels.extend([label] * len(class_images))
            print(f"  {class_name}: {len(class_images)} images")
        else:
            print(f"  ⚠ {class_name} directory not found: {class_dir}")
    
    print(f"  Total training samples: {len(train_images)}")
    
    # ================================================================================
    # Split Training Data into Train/Val using stratified split
    # ================================================================================
    
    train_images_split, val_images_split, train_labels_split, val_labels_split = train_test_split(
        train_images,
        train_labels,
        test_size=val_split,
        random_state=random_state,
        stratify=train_labels 
    )
    
    print(f"\n[BRISC2025 LOADER] Train/Val Split:")
    print(f"  Train: {len(train_images_split)} samples")
    print(f"  Val: {len(val_images_split)} samples")
    
    # Print class distribution for validation
    val_labels_array = np.array(val_labels_split)
    print(f"\n[BRISC2025 LOADER] Validation Class Distribution:")
    for class_name, label in class_mapping.items():
        count = np.sum(val_labels_array == label)
        print(f"  {class_name}: {count} images")
    
    # ================================================================================
    # Load Test Data (from classification_task/test/)
    # ================================================================================
    
    test_path = classification_path / 'test'
    test_images = []
    test_labels = []
    
    print(f"\n[BRISC2025 LOADER] Loading Test Data:")
    for class_name, label in class_mapping.items():
        class_dir = test_path / class_name
        if class_dir.exists():
            class_images = sorted(class_dir.glob('*.jpg'))
            test_images.extend([str(img) for img in class_images])
            test_labels.extend([label] * len(class_images))
            print(f"  {class_name}: {len(class_images)} images")
        else:
            print(f"  ⚠ {class_name} directory not found: {class_dir}")
    
    print(f"  Total test samples: {len(test_images)}")
    
    # ================================================================================
    # Create Datasets
    # ================================================================================
    
    train_dataset = BrainTumorDataset(train_images_split, train_labels_split, transform=transform)
    val_dataset = BrainTumorDataset(val_images_split, val_labels_split, transform=transform)
    test_dataset = BrainTumorDataset(test_images, test_labels, transform=transform)
    
    # ================================================================================
    # Create DataLoaders
    # ================================================================================
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    print(f"\n[BRISC2025 LOADER] DataLoaders Created:")
    print(f"  Image size: {image_size}x{image_size}")
    print(f"  Batch size: {batch_size}")
    print(f"  Train batches: {len(train_loader)}")
    print(f"  Val batches: {len(val_loader)}")
    print(f"  Test batches: {len(test_loader)}")
    print()
    
    return train_loader, val_loader, test_loader


def load_dataset_config(config_path: str) -> Dict:
    """
    Load dataset configuration from YAML file.
    
    Args:
        config_path: Path to dataset config YAML
        
    Returns:
        Dictionary containing dataset configuration
    """
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config
