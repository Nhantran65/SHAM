"""
ISLES2022 stratified dataloader.

Loads manifest-based binary classification splits from:
datasets/isles2022_stratified/{train,val,test}/
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src.utils.io_utils import load_config


class ISLES2022StratifiedDataset(Dataset):
    """Dataset for manifest-based ISLES2022 split."""

    def __init__(self, manifest_path: Path, dataset_root: Path, transform: Optional[transforms.Compose] = None):
        self.manifest_path = Path(manifest_path)
        self.dataset_root = Path(dataset_root)
        self.transform = transform

        self.df = pd.read_csv(self.manifest_path)
        self.labels = self.df["label"].values

        print(f"Loaded {len(self.df)} samples from {self.manifest_path.name}")
        print(f"  Positive: {(self.labels == 1).sum()}, Negative: {(self.labels == 0).sum()}")

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img_path = self.dataset_root / row["image_path"]
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        label = int(row["label"])
        return image, label


def load_dataset_config(config_path: str) -> Dict:
    """Load ISLES dataset config from YAML."""
    return load_config(config_path)


def get_isles2022_stratified_dataloaders(
    dataset_config_path: str, batch_size: int = 32, num_workers: int = 8
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Create train/val/test dataloaders from ISLES config."""
    config = load_dataset_config(dataset_config_path)
    dataset_path = Path(config["dataset_path"])
    image_size = int(config.get("image_size", 224))

    norm_cfg = config.get("normalization", {})
    mean = norm_cfg.get("mean", [0.485, 0.456, 0.406])
    std = norm_cfg.get("std", [0.229, 0.224, 0.225])

    aug_cfg = config.get("augmentation", {})
    train_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=float(aug_cfg.get("horizontal_flip_p", 0.5))),
            transforms.RandomRotation(float(aug_cfg.get("rotation_deg", 10))),
            transforms.ColorJitter(
                brightness=float(aug_cfg.get("brightness", 0.2)),
                contrast=float(aug_cfg.get("contrast", 0.2)),
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )
    eval_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )

    # Manifests store paths relative to dataset_path.parent (e.g. datasets/...)
    base_root = dataset_path.parent
    train_dataset = ISLES2022StratifiedDataset(
        manifest_path=dataset_path / "train" / "train_manifest.csv",
        dataset_root=base_root,
        transform=train_transform,
    )
    val_dataset = ISLES2022StratifiedDataset(
        manifest_path=dataset_path / "val" / "val_manifest.csv",
        dataset_root=base_root,
        transform=eval_transform,
    )
    test_dataset = ISLES2022StratifiedDataset(
        manifest_path=dataset_path / "test" / "test_manifest.csv",
        dataset_root=base_root,
        transform=eval_transform,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    return train_loader, val_loader, test_loader

