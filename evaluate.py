import argparse
import sys
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
import timm

from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score,
    precision_score, recall_score, f1_score, roc_auc_score,
    roc_curve, auc, ConfusionMatrixDisplay
)
import matplotlib.pyplot as plt

from data_loader import get_dataloaders


class StrokeEvaluator:
    """
    Evaluator for stroke classification models on binary task.
    Converts 3-class output to binary (Normal vs Stroke).
    """
    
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
    
    def __init__(self, model_name: str, weights_path: str, device: str = 'cuda:1'):
        """
        Initialize evaluator.
        
        Args:
            model_name: Name of model architecture
            weights_path: Path to saved weights (.pth file)
            device: Device to evaluate on ('cuda' or 'cpu')
        """
        if model_name not in self.SUPPORTED_MODELS:
            raise ValueError(f"Model {model_name} not in supported models")
        
        if not Path(weights_path).exists():
            raise FileNotFoundError(f"Weights file not found: {weights_path}")
        
        self.model_name = model_name
        self.weights_path = weights_path
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        
        # Load model
        print(f"[INFO] Loading model: {model_name}")
        self.model = timm.create_model(
            model_name=model_name,
            pretrained=False,
            num_classes=3  # 3-class output
        ).to(self.device)
        
        # Load weights
        print(f"[INFO] Loading weights: {weights_path}")
        state_dict = torch.load(weights_path, map_location=self.device)
        self.model.load_state_dict(state_dict)
        self.model.eval()
        
        print(f"[INFO] Model ready on device: {self.device}")
    
    def _convert_to_binary(self, logits_3class: np.ndarray) -> np.ndarray:
        """
        Convert 3-class probabilities to binary prediction.
        
        Binary logic:
        - Normal (class 0): No Stroke (binary 0)
        - Bleeding (class 1): Stroke (binary 1)
        - Ischemia (class 2): Stroke (binary 1)
        
        Args:
            logits_3class: (N, 3) array of class probabilities
            
        Returns:
            (N,) array of binary predictions (0 or 1)
        """
        # Extract probabilities for stroke classes
        p_normal = logits_3class[:, 0]  # P(Normal)
        p_stroke = logits_3class[:, 1] + logits_3class[:, 2]  # P(Bleeding) + P(Ischemia)
        
        # Binary prediction: 0 if Normal, 1 if Stroke
        binary_preds = (p_stroke > p_normal).astype(int)
        
        return binary_preds, p_stroke
    
    def evaluate_binary(self, test_loader) -> Dict[str, float]:
        """
        Evaluate model on binary test set.
        
        Args:
            test_loader: Test data loader
            
        Returns:
            Dictionary of evaluation metrics
        """
        print("\n" + "="*80)
        print(f"Evaluating {self.model_name} on Binary Test Set")
        print("="*80 + "\n")
        
        all_preds_3class = []
        all_probs_3class = []
        all_labels_binary = []
        
        self.model.eval()
        
        with torch.no_grad():
            for batch_idx, (images, labels) in enumerate(test_loader):
                images, labels = images.to(self.device), labels.to(self.device)
                
                # Forward pass
                outputs_3class = self.model(images)
                probs_3class = torch.softmax(outputs_3class, dim=1)
                
                all_preds_3class.extend(outputs_3class.cpu().numpy())
                all_probs_3class.extend(probs_3class.cpu().numpy())
                all_labels_binary.extend(labels.cpu().numpy())
                
                if (batch_idx + 1) % 10 == 0:
                    print(f"Evaluated {batch_idx + 1}/{len(test_loader)} batches")
        
        # Convert to arrays
        all_probs_3class = np.array(all_probs_3class)
        all_labels_binary = np.array(all_labels_binary)
        
        # Convert to binary
        all_preds_binary, all_probs_stroke = self._convert_to_binary(all_probs_3class)
        
        # Calculate metrics
        accuracy = accuracy_score(all_labels_binary, all_preds_binary)
        precision = precision_score(all_labels_binary, all_preds_binary, zero_division=0)
        recall = recall_score(all_labels_binary, all_preds_binary, zero_division=0)
        f1 = f1_score(all_labels_binary, all_preds_binary, zero_division=0)
        
        # AUROC
        try:
            auroc = roc_auc_score(all_labels_binary, all_probs_stroke)
        except:
            auroc = 0.0
        
        # ROC curve
        try:
            fpr, tpr, thresholds = roc_curve(all_labels_binary, all_probs_stroke)
        except:
            fpr, tpr, thresholds = [0], [0], [0]
        
        metrics = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'auroc': auroc,
            'fpr': fpr,
            'tpr': tpr,
            'cm': confusion_matrix(all_labels_binary, all_preds_binary)
        }
        
        # Print results
        print("\nBinary Classification Report:")
        print(classification_report(
            all_labels_binary, all_preds_binary,
            target_names=['No Stroke', 'Stroke']
        ))
        
        print(f"\nBinary Metrics:")
        print(f"  Accuracy: {accuracy:.4f}")
        print(f"  Precision: {precision:.4f}")
        print(f"  Recall: {recall:.4f}")
        print(f"  F1-Score: {f1:.4f}")
        print(f"  AUROC: {auroc:.4f}")
        
        print(f"\nConfusion Matrix:")
        print(metrics['cm'])
        
        return metrics
    
    def save_results(self, metrics: Dict, output_dir: str = './evaluation_results'):
        """
        Save evaluation results and plots.
        
        Args:
            metrics: Evaluation metrics dictionary
            output_dir: Directory to save results
        """
        Path(output_dir).mkdir(exist_ok=True)
        
        # Save metrics as text
        metrics_path = Path(output_dir) / f'{self.model_name}_metrics.txt'
        with open(metrics_path, 'w') as f:
            f.write(f"Evaluation Results for {self.model_name}\n")
            f.write("="*50 + "\n\n")
            f.write(f"Accuracy: {metrics['accuracy']:.4f}\n")
            f.write(f"Precision: {metrics['precision']:.4f}\n")
            f.write(f"Recall: {metrics['recall']:.4f}\n")
            f.write(f"F1-Score: {metrics['f1']:.4f}\n")
            f.write(f"AUROC: {metrics['auroc']:.4f}\n")
            f.write(f"\nConfusion Matrix:\n{metrics['cm']}\n")
        
        print(f"\n[SAVED] Metrics: {metrics_path}")
        
        # Save ROC curve
        if len(metrics['fpr']) > 1:
            roc_path = Path(output_dir) / f'{self.model_name}_roc_curve.png'
            plt.figure(figsize=(8, 6))
            plt.plot(metrics['fpr'], metrics['tpr'], label=f"AUC = {metrics['auroc']:.3f}")
            plt.plot([0, 1], [0, 1], 'k--', label='Random')
            plt.xlabel('False Positive Rate')
            plt.ylabel('True Positive Rate')
            plt.title(f'ROC Curve - {self.model_name}')
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.savefig(roc_path, dpi=150, bbox_inches='tight')
            plt.close()
            print(f"[SAVED] ROC Curve: {roc_path}")
        
        # Save confusion matrix
        cm_path = Path(output_dir) / f'{self.model_name}_confusion_matrix.png'
        plt.figure(figsize=(8, 6))
        disp = ConfusionMatrixDisplay(confusion_matrix=metrics['cm'],
                                     display_labels=['No Stroke', 'Stroke'])
        disp.plot(cmap=plt.cm.Blues)
        plt.title(f'Confusion Matrix - {self.model_name}')
        plt.savefig(cm_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"[SAVED] Confusion Matrix: {cm_path}")


def main():
    parser = argparse.ArgumentParser(description='Evaluate stroke classification model')
    parser.add_argument('--model_name', type=str, required=True,
                        help='Model name (must match training model)')
    parser.add_argument('--weights_path', type=str, required=True,
                        help='Path to saved model weights (.pth file)')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device (cuda or cpu)')
    parser.add_argument('--save_results', action='store_true',
                        help='Save evaluation results and plots')
    
    args = parser.parse_args()
    
    # Initialize evaluator
    try:
        evaluator = StrokeEvaluator(
            model_name=args.model_name,
            weights_path=args.weights_path,
            device=args.device
        )
    except Exception as e:
        print(f"[ERROR] Failed to initialize evaluator: {e}")
        sys.exit(1)
    
    # Load test data
    print("[INFO] Loading test data...")
    _, _, test_loader = get_dataloaders(
        processed_data_path='/root/kiet/first_paper/processed_data',
        external_test_path='/root/kiet/first_paper/dataset/Brain_Stroke_CT_Dataset/External_Test',
        batch_size=32,
        num_workers=8
    )
    
    # Evaluate
    metrics = evaluator.evaluate_binary(test_loader)
    
    # Save results
    if args.save_results:
        evaluator.save_results(metrics)
    
    print("\n" + "="*80)
    print("Evaluation Complete!")
    print("="*80 + "\n")


if __name__ == '__main__':
    main()
