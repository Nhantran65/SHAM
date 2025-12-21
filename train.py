import os
import sys
import argparse
import json
from pathlib import Path
from typing import Dict, Tuple, List

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
import torch.amp
from torch.amp import GradScaler
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
import timm
from tqdm import tqdm

from sklearn.metrics import (
    f1_score, precision_score, recall_score, accuracy_score,
    roc_auc_score, classification_report
)

from data_loader import get_dataloaders


class StrokeTrainer:
    """
    Trainer for stroke classification models.
    """
    
    # 10 selected models
    SUPPORTED_MODELS = [
        'resnet101',
        'densenet201',
        'inception_v3',
        'tf_efficientnetv2_m.in21k_ft_in1k',
        'convnext_base',
        'regnetx_160',
        'vit_base_patch16_224',
        'swin_base_patch4_window7_224',
        'maxvit_tiny_tf_224',
        'volo_d1_224'
    ]
    
    def __init__(self, model_name: str, epochs: int, batch_size: int, lr: float, 
                 device: str = 'cuda', class_weights: torch.Tensor = None):
        """
        Initialize the trainer.
        
        Args:
            model_name: Name of model to train (from SUPPORTED_MODELS)
            epochs: Number of training epochs
            batch_size: Batch size for training
            lr: Learning rate
            device: Device to train on ('cuda' or 'cpu')
            class_weights: Optional tensor of weights for CrossEntropyLoss
        """
        if model_name not in self.SUPPORTED_MODELS:
            raise ValueError(f"Model {model_name} not in supported models: {self.SUPPORTED_MODELS}")
        
        self.model_name = model_name
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        
        # Create weights directory
        Path('./refactored_pipeline/weights').mkdir(exist_ok=True)
        Path('./refactored_pipeline/logs').mkdir(exist_ok=True)
        
        # Initialize model
        print(f"[INFO] Loading model: {model_name}")
        self.model = timm.create_model(
            model_name=model_name,
            pretrained=True,
            num_classes=3  # 3-class classification
        ).to(self.device)
        
        # Loss and optimizer
        if class_weights is not None:
            class_weights = class_weights.to(self.device)
            print(f"[INFO] Using weighted CrossEntropyLoss: {class_weights.cpu().numpy()}")
        self.criterion = nn.CrossEntropyLoss(weight=class_weights)
        
        self.optimizer = AdamW(self.model.parameters(), lr=lr, weight_decay=1e-5)
        self.scaler = GradScaler()
        
        # Learning rate scheduler
        self.scheduler = CosineAnnealingLR(self.optimizer, T_max=epochs, eta_min=1e-6)
        
        # Best validation F1 score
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
        
        print(f"[INFO] Model loaded to device: {self.device}")
        print(f"[INFO] Total parameters: {self._count_parameters():,}")
        print(f"[INFO] Learning rate scheduler: CosineAnnealingLR (T_max={epochs}, eta_min=1e-6)")
    
    def _count_parameters(self) -> int:
        """Count total trainable parameters."""
        return sum(p.numel() for p in self.model.parameters() if p.requires_grad)
    
    def train_epoch(self, train_loader) -> float:
        """
        Train for one epoch.
        """
        self.model.train()
        total_loss = 0.0
        
        pbar = tqdm(train_loader, desc="Training", leave=False)
        
        for batch_idx, (images, labels) in enumerate(pbar):
            images, labels = images.to(self.device), labels.to(self.device)
            
            self.optimizer.zero_grad()
            
            # Forward pass with modern AMP
            with torch.amp.autocast(device_type="cuda" if self.device.type == "cuda" else "cpu"):
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
            
            # Backward pass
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
        """
        Validate the model.
        """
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
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})
        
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
        """
        Save model checkpoint if validation F1-score improved.
        """
        current_f1 = metrics['f1']
        
        if current_f1 > self.best_f1:
            self.best_f1 = current_f1
            self.best_epoch = epoch
            
            checkpoint_path = f'./refactored_pipeline/weights/{self.model_name}_best.pth'
            torch.save(self.model.state_dict(), checkpoint_path)
            print(f"  ✓ Best model saved: {checkpoint_path} (F1: {current_f1:.4f})")
    
    def train(self, train_loader, val_loader):
        """
        Main training loop.
        """
        print(f"\n{'='*80}")
        print(f"Training {self.model_name} for {self.epochs} epochs")
        print(f"{'='*80}\n")
        
        epoch_pbar = tqdm(range(self.epochs), desc="Epochs")
        
        for epoch in epoch_pbar:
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
            
            print(f"Epoch [{epoch+1}/{self.epochs}] | "
                  f"Train Loss: {train_loss:.4f} | "
                  f"Val Loss: {val_metrics['loss']:.4f} | "
                  f"F1: {val_metrics['f1']:.4f} | "
                  f"Acc: {val_metrics['accuracy']:.4f} | "
                  f"LR: {current_lr:.2e}")
            
            self.save_checkpoint(epoch, val_metrics)
        
        print(f"\nTraining Complete! Best F1: {self.best_f1:.4f} at Epoch {self.best_epoch+1}")
        
        history_path = f'./refactored_pipeline/logs/{self.model_name}_history.json'
        with open(history_path, 'w') as f:
            json.dump(self.history, f, indent=2)


def calculate_class_weights(dataset):
    """
    Calculate class weights inversely proportional to class frequencies.
    """
    labels = dataset.labels
    class_counts = np.bincount(labels)
    total_samples = len(labels)
    # Weight = total_samples / (num_classes * class_count)
    weights = total_samples / (len(class_counts) * class_counts)
    return torch.tensor(weights, dtype=torch.float)


def main():
    parser = argparse.ArgumentParser(description='Train refactored stroke classification model')
    parser.add_argument('--model_name', type=str, required=True)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--num_workers', type=int, default=32)
    
    args = parser.parse_args()
    
    print("[INFO] Loading data from preprocessed_dataset_v2...")
    train_loader, val_loader, _ = get_dataloaders(
        processed_data_path='/root/kiet/fun/preprocessed_dataset_v2',
        external_test_path='/root/kiet/fun/dataset/Brain_Stroke_CT_Dataset/External_Test',
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    
    # Calculate weights from training dataset
    print("[INFO] Calculating class weights for loss balancing...")
    class_weights = calculate_class_weights(train_loader.dataset)
    
    trainer = StrokeTrainer(
        model_name=args.model_name,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        device=args.device,
        class_weights=class_weights
    )
    
    trainer.train(train_loader, val_loader)


if __name__ == '__main__':
    main()
