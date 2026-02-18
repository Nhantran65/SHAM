"""
BraTS2020 HDF5 dataloader for binary slice classification.

Reads split metadata CSV files and corresponding HDF5 slices:
  - image: (H, W, 4) MRI modalities
  - mask:  (H, W, 3) lesion masks

For classification, this loader uses metadata target labels and one selected MRI
channel (default T1ce, channel index 1), then converts to RGB for ConvNeXt.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import h5py
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src.utils.io_utils import load_config


def _normalize_to_uint8(image_2d: np.ndarray) -> np.ndarray:
    """Per-slice min-max normalization to uint8 [0, 255]."""
    image_2d = image_2d.astype(np.float32)
    min_val = float(image_2d.min())
    max_val = float(image_2d.max())
    if max_val > min_val:
        image_2d = (image_2d - min_val) / (max_val - min_val)
    else:
        image_2d = np.zeros_like(image_2d, dtype=np.float32)
    return (image_2d * 255.0).clip(0, 255).astype(np.uint8)


def _normalize_mean_std(mean_cfg, std_cfg):
    """Ensure 3-channel normalization stats for RGB tensors."""
    mean = list(mean_cfg) if isinstance(mean_cfg, (list, tuple)) else [float(mean_cfg)]
    std = list(std_cfg) if isinstance(std_cfg, (list, tuple)) else [float(std_cfg)]

    if len(mean) == 1:
        mean = mean * 3
    if len(std) == 1:
        std = std * 3
    return mean, std


class BraTS2020SliceDataset(Dataset):
    """Slice-level BraTS2020 dataset backed by HDF5 files."""

    def __init__(
        self,
        metadata_csv: Path,
        hdf5_dir: Path,
        use_channel: int = 1,
        transform: transforms.Compose | None = None,
    ) -> None:
        self.metadata_csv = Path(metadata_csv)
        self.hdf5_dir = Path(hdf5_dir)
        self.use_channel = int(use_channel)
        self.transform = transform

        self.df = pd.read_csv(self.metadata_csv)
        required_cols = {"volume", "slice", "target"}
        missing = required_cols - set(self.df.columns)
        if missing:
            raise ValueError(f"Missing required metadata columns: {sorted(missing)}")

        self.labels = self.df["target"].astype(int).to_numpy()

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        volume_id = int(row["volume"])
        slice_idx = int(row["slice"])
        label = int(row["target"])

        h5_path = self.hdf5_dir / f"volume_{volume_id}_slice_{slice_idx}.h5"
        if not h5_path.exists():
            raise FileNotFoundError(f"Missing HDF5 file: {h5_path}")

        with h5py.File(h5_path, "r") as f:
            image_4ch = f["image"][:]  # Expected shape: (H, W, 4)

        if image_4ch.ndim != 3 or self.use_channel >= image_4ch.shape[2]:
            raise ValueError(
                f"Invalid image shape {image_4ch.shape} or channel index {self.use_channel} at {h5_path}"
            )

        image_gray = image_4ch[:, :, self.use_channel]
        image_uint8 = _normalize_to_uint8(image_gray)
        image_rgb = np.stack([image_uint8, image_uint8, image_uint8], axis=-1)

        if self.transform is not None:
            image_tensor = self.transform(image_rgb)
        else:
            image_tensor = torch.from_numpy(image_rgb).permute(2, 0, 1).float() / 255.0

        return image_tensor, label


def load_dataset_config(config_path: str) -> Dict:
    """Load BraTS2020 config YAML."""
    return load_config(config_path)


def get_brats2020_dataloaders(
    dataset_config_path: str,
    batch_size: int = 32,
    num_workers: int = 4,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Create train/val/test dataloaders for BraTS2020."""
    config = load_dataset_config(dataset_config_path)
    data_root = Path(config["data_root"])
    hdf5_dir = data_root / config["hdf5_path"]

    image_size = int(config.get("image_size", 224))
    use_channel = int(config.get("processing", {}).get("use_channel", 1))
    norm_cfg = config.get("normalization", {})
    mean, std = _normalize_mean_std(
        norm_cfg.get("mean", [0.485, 0.456, 0.406]),
        norm_cfg.get("std", [0.229, 0.224, 0.225]),
    )

    aug_cfg = config.get("augmentation", {})
    train_tfms = [transforms.ToPILImage(), transforms.Resize((image_size, image_size))]
    if bool(aug_cfg.get("enabled", False)):
        if bool(aug_cfg.get("horizontal_flip", True)):
            train_tfms.append(transforms.RandomHorizontalFlip(p=0.5))
        rotate_deg = float(aug_cfg.get("rotate_degrees", 0))
        if rotate_deg > 0:
            train_tfms.append(transforms.RandomRotation(rotate_deg))
    train_tfms.extend([transforms.ToTensor(), transforms.Normalize(mean=mean, std=std)])
    train_transform = transforms.Compose(train_tfms)

    eval_transform = transforms.Compose(
        [
            transforms.ToPILImage(),
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )

    train_csv = data_root / config.get("train_metadata", "train.csv")
    val_csv = data_root / config.get("val_metadata", "val.csv")
    test_csv = data_root / config.get("test_metadata", "test.csv")

    train_dataset = BraTS2020SliceDataset(
        metadata_csv=train_csv,
        hdf5_dir=hdf5_dir,
        use_channel=use_channel,
        transform=train_transform,
    )
    val_dataset = BraTS2020SliceDataset(
        metadata_csv=val_csv,
        hdf5_dir=hdf5_dir,
        use_channel=use_channel,
        transform=eval_transform,
    )
    test_dataset = BraTS2020SliceDataset(
        metadata_csv=test_csv,
        hdf5_dir=hdf5_dir,
        use_channel=use_channel,
        transform=eval_transform,
    )

    print("\n[BRATS2020 LOADER] Loaded metadata:")
    print(f"  train: {len(train_dataset)} samples from {train_csv}")
    print(f"  val:   {len(val_dataset)} samples from {val_csv}")
    print(f"  test:  {len(test_dataset)} samples from {test_csv}")
    print(f"  hdf5:  {hdf5_dir}")
    print(f"  use_channel: {use_channel}")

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

