#!/usr/bin/env python3
"""
SHAM Training Pipeline
Finetunes ConvNeXt or other supported models on specified datasets.

Usage:
    python src/pipelines/train.py --dataset_config configs/datasets/brain_stroke.yaml --model_config configs/model.yaml
"""

import sys
import argparse
import json
import logging
from pathlib import Path
from typing import Dict, Tuple, List, Optional
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.amp import GradScaler, autocast
import timm
from tqdm import tqdm

from sklearn.metrics import (
    f1_score, precision_score, recall_score, accuracy_score,
    roc_auc_score
)

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.core.data_loader import get_dataloaders
from src.core.brisc2025_loader import get_brisc2025_dataloaders
from src.core.brats2020_loader import get_brats2020_dataloaders
from src.core.isles2022_loader import get_isles2022_stratified_dataloaders
from src.core.model import load_model_from_config
from src.utils.io_utils import load_config, create_output_directory

# Setup Logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)


class ModelTrainer:
    """
    Trainer for stroke classification model.
    """
    
    def __init__(self, 
                 model: nn.Module,
                 model_name: str,
                 dataset_name: str,
                 epochs: int,
                 lr: float,
                 device: str = 'cuda',
                 class_weights: Optional[torch.Tensor] = None,
                 output_dir: Optional[Path] = None,
                 early_stopping_patience: Optional[int] = None):
        
        self.model = model
        self.model_name = model_name
        self.dataset_name = dataset_name
        self.epochs = epochs
        self.lr = lr
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.early_stopping_patience = early_stopping_patience
        
        # Setup directories
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        if output_dir:
            self.output_dir = output_dir
        else:
            self.output_dir = PROJECT_ROOT / 'results' / 'training' / f"{model_name}_{dataset_name}_{timestamp}"
        
        self.weights_dir = PROJECT_ROOT / 'weights' / model_name
        self.logs_dir = self.output_dir / 'logs'
        
        create_output_directory(self.output_dir)
        create_output_directory(self.weights_dir)
        create_output_directory(self.logs_dir)
        
        # Move model to device
        self.model = self.model.to(self.device)
        
        # Loss and optimizer
        if class_weights is not None:
            class_weights = class_weights.to(self.device)
            logger.info(f"Using weighted CrossEntropyLoss: {class_weights.cpu().numpy()}")
        
        self.criterion = nn.CrossEntropyLoss(weight=class_weights)
        self.optimizer = AdamW(self.model.parameters(), lr=lr, weight_decay=1e-5)
        self.scaler = GradScaler()
        
        # Scheduler
        self.scheduler = CosineAnnealingLR(self.optimizer, T_max=epochs, eta_min=1e-6)
        
        # Metrics tracking
        self.best_f1 = 0.0
        self.best_epoch = 0
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'val_f1': [],
            'val_accuracy': [],
            'val_auroc': [],
            'learning_rate': []
        }
        
        logger.info(f"Model loaded to device: {self.device}")
        logger.info(f"Output directory: {self.output_dir}")
        if self.early_stopping_patience is not None:
            logger.info(f"Early stopping enabled (patience={self.early_stopping_patience})")

    def train_epoch(self, train_loader) -> float:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        
        pbar = tqdm(train_loader, desc="Training", leave=False)
        
        for images, labels in pbar:
            images, labels = images.to(self.device), labels.to(self.device)
            
            self.optimizer.zero_grad()
            
            # AMP Forward
            with autocast(device_type='cuda'):
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
            
            # Backward
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            
            total_loss += loss.item()
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        return total_loss / len(train_loader)

    @torch.no_grad()
    def validate(self, val_loader) -> Dict[str, float]:
        """Validate the model."""
        self.model.eval()
        
        all_preds = []
        all_labels = []
        all_probs = []
        total_loss = 0.0
        
        pbar = tqdm(val_loader, desc="Validation", leave=False)
        
        for images, labels in pbar:
            images, labels = images.to(self.device), labels.to(self.device)
            
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)
            
            probs = torch.softmax(outputs, dim=1)
            preds = outputs.argmax(dim=1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
            total_loss += loss.item()
        
        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)
        all_probs = np.array(all_probs)
        
        metrics = {
            'loss': total_loss / len(val_loader),
            'f1': f1_score(all_labels, all_preds, average='macro', zero_division=0),
            'accuracy': accuracy_score(all_labels, all_preds),
            'precision': precision_score(all_labels, all_preds, average='macro', zero_division=0),
            'recall': recall_score(all_labels, all_preds, average='macro', zero_division=0),
        }
        
        try:
            metrics['auroc'] = roc_auc_score(all_labels, all_probs, multi_class='ovr', average='macro')
        except:
            metrics['auroc'] = 0.0
            
        return metrics

    def save_checkpoint(self, epoch: int, metrics: Dict[str, float]):
        """Save best model based on F1 score."""
        current_f1 = metrics['f1']
        
        if current_f1 > self.best_f1:
            self.best_f1 = current_f1
            self.best_epoch = epoch
            
            # Save architecture independent weights
            checkpoint_path = self.weights_dir / f"{self.dataset_name}_best.pth"
            torch.save(self.model.state_dict(), checkpoint_path)
            logger.info(f"✓ Saved best model: {checkpoint_path} (F1: {current_f1:.4f})")
            
            # Also save to output dir for history
            history_ckpt = self.output_dir / f"checkpoint_epoch_{epoch+1}.pth"
            torch.save(self.model.state_dict(), history_ckpt)

    def fit(self, train_loader, val_loader):
        """Execute training loop."""
        logger.info(f"Starting training for {self.epochs} epochs")
        no_improve_epochs = 0
        
        for epoch in range(self.epochs):
            train_loss = self.train_epoch(train_loader)
            self.history['train_loss'].append(train_loss)
            
            val_metrics = self.validate(val_loader)
            self.history['val_loss'].append(val_metrics['loss'])
            self.history['val_f1'].append(val_metrics['f1'])
            self.history['val_accuracy'].append(val_metrics['accuracy'])
            self.history['val_auroc'].append(val_metrics['auroc'])
            
            current_lr = self.optimizer.param_groups[0]['lr']
            self.history['learning_rate'].append(current_lr)
            self.scheduler.step()
            
            logger.info(
                f"Epoch [{epoch+1}/{self.epochs}] | "
                f"Train: {train_loss:.4f} | "
                f"Val: {val_metrics['loss']:.4f} | "
                f"F1: {val_metrics['f1']:.4f} | "
                f"Acc: {val_metrics['accuracy']:.4f} | "
                f"LR: {current_lr:.2e}"
            )
            
            prev_best = self.best_f1
            self.save_checkpoint(epoch, val_metrics)
            if val_metrics['f1'] > prev_best:
                no_improve_epochs = 0
            else:
                no_improve_epochs += 1
                if self.early_stopping_patience is not None and no_improve_epochs >= self.early_stopping_patience:
                    logger.info(
                        f"Early stopping triggered at epoch {epoch+1} "
                        f"(no val F1 improvement for {no_improve_epochs} epochs)."
                    )
                    break
            
        logger.info(f"Training Complete! Best F1: {self.best_f1:.4f} at Epoch {self.best_epoch+1}")
        
        # Save history
        with open(self.logs_dir / 'history.json', 'w') as f:
            json.dump(self.history, f, indent=2)


def calculate_class_weights(dataset) -> torch.Tensor:
    """Calculate balanced class weights."""
    if hasattr(dataset, 'labels'):
        labels = dataset.labels
        class_counts = np.bincount(labels)
        total_samples = len(labels)
        weights = total_samples / (len(class_counts) * class_counts)
        return torch.tensor(weights, dtype=torch.float)
    return None


def main():
    parser = argparse.ArgumentParser(description='SHAM Model Training Pipeline')
    parser.add_argument('--dataset_config', type=str, required=True, help='Path to dataset config yaml')
    parser.add_argument('--model_config', type=str, required=True, help='Path to model config yaml')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--num_workers', type=int, default=8)
    parser.add_argument('--output_dir', type=str, default=None)
    
    args = parser.parse_args()
    
    # Load configs
    dataset_cfg = load_config(args.dataset_config)
    model_cfg = load_config(args.model_config)
    
    logger.info(f"Dataset: {dataset_cfg['name']}")
    logger.info(f"Model: {model_cfg['model_name']}")
    
    # Load Data - Detect dataset type and use appropriate loader
    dataset_name = dataset_cfg['name']
    
    if dataset_name == 'brisc2025':
        logger.info("Using BRISC2025 dataloader (Brain Tumor MRI)")
        train_loader, val_loader, test_loader = get_brisc2025_dataloaders(
            dataset_config_path=args.dataset_config,
            batch_size=args.batch_size,
            num_workers=args.num_workers
        )
    elif dataset_name == 'brats2020':
        logger.info("Using BraTS2020 HDF5 dataloader")
        train_loader, val_loader, test_loader = get_brats2020_dataloaders(
            dataset_config_path=args.dataset_config,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
        )
    elif dataset_name == 'isles2022_stratified':
        logger.info("Using ISLES2022 stratified dataloader")
        train_loader, val_loader, test_loader = get_isles2022_stratified_dataloaders(
            dataset_config_path=args.dataset_config,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
        )
    else:
        logger.info(f"Using default dataloader for {dataset_name}")
        train_loader, val_loader, test_loader = get_dataloaders(
            processed_data_path=dataset_cfg['processed_data_path'],
            external_test_path=dataset_cfg['external_test_path'],
            batch_size=args.batch_size,
            image_size=dataset_cfg.get('image_size', 224),
            num_workers=args.num_workers,
        )
    
    # Calculate class weights
    class_weights = None
    if dataset_name != 'brisc2025':
        logger.info("Calculating class weights...")
        class_weights = calculate_class_weights(train_loader.dataset)
    else:
        logger.info("Skipping class weights (BRISC2025 is balanced)")
    
    
    # Load Model
    if dataset_name in ('brisc2025', 'isles2022_stratified', 'brats2020'):
        logger.info("Loading ConvNeXt_Base with ImageNet pretrained weights")
        model = timm.create_model(
            model_name=model_cfg['model_name'],
            pretrained=True, 
            num_classes=dataset_cfg['num_classes']
        )
    else:
        model = load_model_from_config(
            dataset_config_path=args.dataset_config,
            model_config_path=args.model_config,
            weights_key=f'{dataset_name}_best',
            device='cuda' if torch.cuda.is_available() else 'cpu'
        )
    
    # Initialize Trainer
    early_stop_cfg = model_cfg.get('training', {}).get('early_stopping', {})
    early_stopping_patience = None
    if early_stop_cfg.get('enabled', False):
        early_stopping_patience = int(early_stop_cfg.get('patience', 10))

    trainer = ModelTrainer(
        model=model,
        model_name=model_cfg['model_name'],
        dataset_name=dataset_cfg['name'],
        epochs=args.epochs,
        lr=args.lr,
        class_weights=class_weights,
        output_dir=Path(args.output_dir) if args.output_dir else None,
        early_stopping_patience=early_stopping_patience,
    )
    
    trainer.fit(train_loader, val_loader)


if __name__ == '__main__':
    main()
