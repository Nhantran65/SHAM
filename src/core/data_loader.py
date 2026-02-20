import os
import cv2
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple, List, Dict, Optional
from sklearn.model_selection import train_test_split

import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms


class StrokeCTDataset(Dataset):
    """
    PyTorch Dataset class for loading Brain Stroke CT images.
    
    Loads grayscale images and converts them to 3-channel RGB format
    by duplicating the grayscale channel.
    """
    
    def __init__(self, image_paths: List[str], labels: List[int], transform=None):
        """
        Initialize the dataset.
        
        Args:
            image_paths: List of paths to image files
            labels: List of class labels corresponding to each image
            transform: Optional albumentations/torchvision transforms to apply
        """
        self.image_paths = image_paths
        self.labels = labels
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
        
        # Load image as grayscale
        image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        
        if image is None:
            raise ValueError(f"Failed to load image: {image_path}")
        
        # Convert grayscale to RGB by duplicating channel
        # Shape: (H, W) -> (H, W, 3)
        image_rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        
        # Apply transforms if provided
        # torchvision.transforms.Compose returns tensor directly (not dict)
        if self.transform is not None:
            image_rgb = self.transform(image_rgb)
        else:
            # If no transform, manually convert to tensor
            image_rgb = torch.from_numpy(image_rgb).permute(2, 0, 1).float() / 255.0
        
        return image_rgb, label


def get_dataloaders(
    processed_data_path: str,
    external_test_path: str,
    batch_size: int = 32,
    image_size: int = 224,
    num_workers: int = 4
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create and return train, validation, and test dataloaders using preprocessed data.
    
    Uses the augmented dataset created in Phase 1:
    - processed_data_path/train/: Augmented training images (Normal, Bleeding, Ischemia)
    - processed_data_path/val/: Validation images (Normal, Bleeding, Ischemia)
    - external_test_path/: Binary test set (No Stroke vs Stroke)
    
    Args:
        processed_data_path: Path to processed dataset with train/ and val/ subdirectories
        external_test_path: Path to external test set with PNG/ and labels.csv
        batch_size: Batch size for dataloaders
        image_size: Size to resize images to (default: 224 for ImageNet models)
        num_workers: Number of workers for data loading
        
    Returns:
        Tuple of (train_loader, val_loader, test_loader)
    """
    
    # Define transforms
    # ================================================================================
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],  # ImageNet normalization
            std=[0.229, 0.224, 0.225]
        )
    ])
    
    class_to_label = {'Normal': 0, 'Bleeding': 1, 'Ischemia': 2}
    
    # ================================================================================
    # Load Training Data (from processed_data/train/)
    # ================================================================================
    
    processed_data_path = Path(processed_data_path)
    train_path = processed_data_path / 'train'
    
    train_images = []
    train_labels = []
    
    print(f"\n[DATA LOADER] Loading Training Data:")
    for class_name, label in class_to_label.items():
        class_dir = train_path / class_name
        if class_dir.exists():
            class_images = sorted(class_dir.glob('*.png'))
            train_images.extend([str(img) for img in class_images])
            train_labels.extend([label] * len(class_images))
            print(f"  {class_name}: {len(class_images)} images")
        else:
            print(f"  ⚠ {class_name} directory not found: {class_dir}")
    
    print(f"  Total training samples: {len(train_images)}")
    
    # ================================================================================
    # Load Validation Data (from processed_data/val/)
    # ================================================================================
    
    val_path = processed_data_path / 'val'
    
    val_images = []
    val_labels = []
    
    print(f"\n[DATA LOADER] Loading Validation Data:")
    for class_name, label in class_to_label.items():
        class_dir = val_path / class_name
        if class_dir.exists():
            class_images = sorted(class_dir.glob('*.png'))
            val_images.extend([str(img) for img in class_images])
            val_labels.extend([label] * len(class_images))
            print(f"  {class_name}: {len(class_images)} images")
        else:
            print(f"  ⚠ {class_name} directory not found: {class_dir}")
    
    print(f"  Total validation samples: {len(val_images)}")
    
    # ================================================================================
    # Load Test Data (from external_test_path/labels.csv)
    # ================================================================================
    
    external_test_path = Path(external_test_path)
    labels_csv = external_test_path / 'labels.csv'
    
    test_images = []
    test_labels = []
    
    print(f"\n[DATA LOADER] Loading Test Data:")
    if labels_csv.exists():
        # Read labels from CSV
        df = pd.read_csv(labels_csv)
        # Support both 'images' and 'PNG' subfolder (dataset-dependent)
        img_subdir = 'images' if (external_test_path / 'images').exists() else 'PNG'
        for _, row in df.iterrows():
            image_id = str(row['image_id'])
            stroke_label = int(row['Stroke'])
            image_path = external_test_path / img_subdir / f"{image_id}.png"
            
            if image_path.exists():
                test_images.append(str(image_path))
                test_labels.append(stroke_label)
    
    if len(test_images) > 0:
        print(f"  Total test samples: {len(test_images)}")
        print(f"    No Stroke (0): {sum(1 for label in test_labels if label == 0)}")
        print(f"    Stroke (1): {sum(1 for label in test_labels if label == 1)}")
    else:
        print(f"  ⚠ No test samples found. Check {labels_csv}")
    
    # ================================================================================
    # Create Datasets
    # ================================================================================
    
    train_dataset = StrokeCTDataset(train_images, train_labels, transform=transform)
    val_dataset = StrokeCTDataset(val_images, val_labels, transform=transform)
    test_dataset = StrokeCTDataset(test_images, test_labels, transform=transform)
    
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
    
    print(f"\n[DATA LOADER] DataLoaders Created:")
    print(f"  Image size: {image_size}x{image_size}")
    print(f"  Batch size: {batch_size}")
    print(f"  Train batches: {len(train_loader)}")
    print(f"  Val batches: {len(val_loader)}")
    print(f"  Test batches: {len(test_loader)}")
    print()
    
    return train_loader, val_loader, test_loader


# def main():
#     """
#     Example usage of the data loader.
#     """
#     # Define paths
#     processed_data_path = '/root/kiet/first_paper/processed_data'
#     external_test_path = '/root/kiet/first_paper/dataset/Brain_Stroke_CT_Dataset/External_Test'
    
#     # Get dataloaders
#     train_loader, val_loader, test_loader = get_dataloaders(
#         processed_data_path=processed_data_path,
#         external_test_path=external_test_path,
#         batch_size=32,
#         val_split=0.1,
#         image_size=224,
#         num_workers=4
#     )
    
#     # Test by loading one batch
#     print("\n[TEST] Loading first batch from train_loader:")
#     batch_images, batch_labels = next(iter(train_loader))
#     print(f"  Batch images shape: {batch_images.shape}")
#     print(f"  Batch labels shape: {batch_labels.shape}")
#     print(f"  Sample labels: {batch_labels[:5].tolist()}")


# if __name__ == '__main__':
#     main()
