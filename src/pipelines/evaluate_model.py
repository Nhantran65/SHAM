#!/usr/bin/env python3
"""
SHAM Model Evaluation Pipeline
Evaluates trained models on the test set and generates performance reports.

Usage:
    python src/pipelines/evaluate_model.py --dataset_config configs/datasets/brisc2025.yaml --model_config configs/model.yaml
"""

import sys
import argparse
import logging
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
from tqdm import tqdm
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, 
    roc_auc_score, confusion_matrix, classification_report, roc_curve, auc
)
from sklearn.preprocessing import label_binarize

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
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def evaluate(model, test_loader, device, num_classes):
    """
    Run evaluation on the test set.
    """
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []
    
    logger.info("Running evaluation on test set...")
    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc="Evaluating"):
            images = images.to(device)
            labels = labels.to(device)
            
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            preds = torch.argmax(probs, dim=1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
            
    return np.array(all_labels), np.array(all_preds), np.array(all_probs)

def plot_confusion_matrix(cm, class_names, output_path):
    """
    Plot and save confusion matrix.
    """
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()

def plot_roc_curver(y_test, y_score, num_classes, class_names, output_path):
    """
    Plot and save ROC curve for multi-class.
    """
    # Binary case: plot ROC for positive class directly.
    if num_classes == 2:
        if y_score.ndim == 2 and y_score.shape[1] >= 2:
            positive_scores = y_score[:, 1]
        else:
            positive_scores = y_score.reshape(-1)

        fpr, tpr, _ = roc_curve(y_test, positive_scores)
        roc_auc_value = auc(fpr, tpr)

        plt.figure(figsize=(10, 8))
        positive_label = class_names[1] if len(class_names) > 1 else "positive"
        plt.plot(fpr, tpr, lw=2, label=f'ROC curve ({positive_label}) area = {roc_auc_value:.2f}')
        plt.plot([0, 1], [0, 1], 'k--', lw=2)
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Receiver Operating Characteristic (ROC)')
        plt.legend(loc="lower right")
        plt.tight_layout()
        plt.savefig(output_path)
        plt.close()
        return

    # Binarize the output
    y_test_bin = label_binarize(y_test, classes=range(num_classes))
    
    fpr = dict()
    tpr = dict()
    roc_auc = dict()
    
    for i in range(num_classes):
        fpr[i], tpr[i], _ = roc_curve(y_test_bin[:, i], y_score[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])
        
    plt.figure(figsize=(10, 8))
    for i in range(num_classes):
        plt.plot(fpr[i], tpr[i], lw=2,
                 label=f'ROC curve of class {class_names[i]} (area = {roc_auc[i]:.2f})')
    
    plt.plot([0, 1], [0, 1], 'k--', lw=2)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC)')
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()

def main():
    parser = argparse.ArgumentParser(description='SHAM Model Evaluation')
    parser.add_argument('--dataset_config', type=str, required=True)
    parser.add_argument('--model_config', type=str, required=True)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--output_dir', type=str, default=None)
    
    args = parser.parse_args()
    
    # Load configs
    dataset_cfg = load_config(args.dataset_config)
    model_cfg = load_config(args.model_config)
    dataset_name = dataset_cfg['name']
    
    # Setup output directory
    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        output_dir = PROJECT_ROOT / 'results' / dataset_name / model_cfg['model_name']
    
    create_output_directory(output_dir)
    logger.info(f"Output directory: {output_dir}")
    
    # Load Data
    if dataset_name == 'brisc2025':
        logger.info("Using BRISC2025 dataloader")
        _, _, test_loader = get_brisc2025_dataloaders(
            dataset_config_path=args.dataset_config,
            batch_size=args.batch_size,
            num_workers=4,
            val_split=0.2
        )
    elif dataset_name == 'brats2020':
        logger.info("Using BraTS2020 HDF5 dataloader")
        _, _, test_loader = get_brats2020_dataloaders(
            dataset_config_path=args.dataset_config,
            batch_size=args.batch_size,
            num_workers=4,
        )
    elif dataset_name == 'isles2022_stratified':
        logger.info("Using ISLES2022 stratified dataloader")
        _, _, test_loader = get_isles2022_stratified_dataloaders(
            dataset_config_path=args.dataset_config,
            batch_size=args.batch_size,
            num_workers=4,
        )
    else:
        logger.info(f"Using default dataloader for {dataset_name}")
        _, _, test_loader = get_dataloaders(
            processed_data_path=dataset_cfg['processed_data_path'],
            external_test_path=dataset_cfg['external_test_path'],
            batch_size=args.batch_size,
            image_size=dataset_cfg.get('image_size', 224),
            num_workers=4,
        )

    # Check for empty test set
    num_test = len(test_loader.dataset)
    if num_test == 0:
        logger.error(
            f"Test set is empty ({num_test} samples). "
            f"Cannot evaluate. Check dataset path and structure (e.g. labels.csv, images/ or PNG/)."
        )
        sys.exit(1)

    # Load Model
    # Important: Load weights specific to the dataset
    weights_key = f'{dataset_name}_best'
    logger.info(f"Loading weights for key: {weights_key}")
    
    model = load_model_from_config(
        dataset_config_path=args.dataset_config,
        model_config_path=args.model_config,
        weights_key=weights_key,
        device=args.device
    )
    
    # Evaluate
    labels, preds, probs = evaluate(
        model=model,
        test_loader=test_loader,
        device=torch.device(args.device),
        num_classes=dataset_cfg['num_classes']
    )

    # Brain stroke: model has 3 classes (Normal, Bleeding, Ischemia) but external test is binary (No Stroke, Stroke)
    # Map: pred 0 -> No Stroke (0), pred 1 or 2 -> Stroke (1)
    eval_num_classes = dataset_cfg['num_classes']
    eval_class_names = dataset_cfg['classes']
    if dataset_name == 'brain_stroke' and probs.shape[1] == 3:
        logger.info("Mapping 3-class model output to binary (No Stroke vs Stroke) for external test")
        preds = (preds >= 1).astype(np.int64)  # 1 if Bleeding or Ischemia
        probs_binary = np.column_stack([
            1 - (probs[:, 1] + probs[:, 2]),  # P(No Stroke) = 1 - P(Stroke)
            probs[:, 1] + probs[:, 2]        # P(Stroke) = P(Bleeding) + P(Ischemia)
        ])
        probs = probs_binary
        eval_num_classes = 2
        eval_class_names = ['No Stroke', 'Stroke']

    # Calculate Metrics
    acc = accuracy_score(labels, preds)
    prec = precision_score(labels, preds, average='macro', zero_division=0)
    rec = recall_score(labels, preds, average='macro', zero_division=0)
    f1 = f1_score(labels, preds, average='macro', zero_division=0)
    try:
        if eval_num_classes == 2:
            # Binary AUROC expects scores for the positive class.
            positive_scores = probs[:, 1] if probs.ndim == 2 and probs.shape[1] >= 2 else probs.reshape(-1)
            auroc = roc_auc_score(labels, positive_scores)
        else:
            auroc = roc_auc_score(labels, probs, multi_class='ovr', average='macro')
    except Exception as exc:
        logger.warning(f"Failed to compute AUROC: {exc}")
        auroc = 0.0

    cm = confusion_matrix(labels, preds)
    
    # Save Metrics to Text File
    metrics_file = output_dir / f"{model_cfg['model_name']}_metrics.txt"
    with open(metrics_file, 'w') as f:
        f.write(f"Evaluation Results for {model_cfg['model_name']} on {dataset_name}\n")
        f.write("="*50 + "\n\n")
        f.write(f"Accuracy: {acc:.4f}\n")
        f.write(f"Precision: {prec:.4f}\n")
        f.write(f"Recall: {rec:.4f}\n")
        f.write(f"F1-Score: {f1:.4f}\n")
        f.write(f"AUROC: {auroc:.4f}\n\n")
        f.write("Confusion Matrix:\n")
        f.write(str(cm))
        f.write("\n\nClassification Report:\n")
        f.write(classification_report(labels, preds, target_names=eval_class_names))
        
    logger.info(f"Metrics saved to {metrics_file}")
    
    # Plotting
    plot_confusion_matrix(cm, eval_class_names, output_dir / f"{model_cfg['model_name']}_confusion_matrix.png")
    logger.info("Confusion matrix plotted")
    
    plot_roc_curver(labels, probs, eval_num_classes, eval_class_names, output_dir / f"{model_cfg['model_name']}_roc_curve.png")
    logger.info("ROC curve plotted")
    
    print("\n" + "="*50)
    print(f"Evaluation Complete! Results saved to: {output_dir}")
    print(f"Accuracy: {acc:.4f} | F1: {f1:.4f} | AUROC: {auroc:.4f}")
    print("="*50 + "\n")

if __name__ == '__main__':
    main()
