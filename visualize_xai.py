import sys
import argparse
import time
import json
from pathlib import Path
from typing import Dict, Tuple, List, Optional
import gc

import numpy as np
import cv2
import torch
import timm
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import shap
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image

from data_loader import StrokeCTDataset


class StrokeCTDatasetWithIDs(StrokeCTDataset):
    """
    Extended StrokeCTDataset that also returns image IDs for matching with overlay files.
    """
    def __init__(self, image_paths: List[str], labels: List[int], transform=None):
        super().__init__(image_paths, labels, transform)
        # Extract image IDs from paths (assumes filename is image_id.png)
        self.image_ids = [Path(path).stem for path in image_paths]
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, str]:
        """
        Load and return a single sample with image ID.
        
        Returns:
            Tuple of (image_tensor, label, image_id)
        """
        image_tensor, label = super().__getitem__(idx)
        return image_tensor, label, self.image_ids[idx]


class XAIVisualizer:
    """
    Explainable AI Visualizer for stroke classification models.
    Generates Grad-CAM and SHAP visualizations for model predictions.
    """
    
    def __init__(self, model_name: str, weights_path: str, device: str = 'cuda', external_test_path: str = None):
        """
        Initialize the XAI visualizer.
        
        Args:
            model_name: Name of model architecture
            weights_path: Path to saved weights (.pth file)
            device: Device to use ('cuda' or 'cpu')
            external_test_path: Path to external test set (for loading overlay images)
        """
        self.model_name = model_name
        self.weights_path = weights_path
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.external_test_path = Path(external_test_path) if external_test_path else None
        
        # Class mappings
        self.class_names = ['Normal', 'Bleeding', 'Ischemia']
        self.binary_names = ['No Stroke', 'Stroke']
        
        # Timing logs
        self.timing_log = []
        
        # Load model
        print(f"[INFO] Loading model: {model_name}")
        self.model = timm.create_model(
            model_name=model_name,
            pretrained=False,
            num_classes=3
        ).to(self.device)
        
        # Load weights
        print(f"[INFO] Loading weights: {weights_path}")
        state_dict = torch.load(weights_path, map_location=self.device)
        self.model.load_state_dict(state_dict)
        self.model.eval()
        
        print(f"[INFO] Model ready on device: {self.device}")
                
        self.grad_cam = None
        self.shap_explainer = None # Initialize SHAP explainer
    
    def _convert_to_binary(self, logits_3class: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Convert 3-class probabilities to binary prediction.
        
        Args:
            logits_3class: (N, 3) array of logits/probabilities
            
        Returns:
            Tuple of (binary_preds, p_stroke, stroke_class_idx)
        """
        p_normal = logits_3class[:, 0]
        p_bleeding = logits_3class[:, 1]
        p_ischemia = logits_3class[:, 2]
        
        p_stroke = p_bleeding + p_ischemia
        binary_preds = (p_stroke > p_normal).astype(int)
        stroke_class_idx = np.where(p_bleeding > p_ischemia, 1, 2)
        
        return binary_preds, p_stroke, stroke_class_idx
    
    def _denormalize_image(self, image_tensor: torch.Tensor) -> np.ndarray:
        """
        Denormalize image from ImageNet normalization.
        
        Args:
            image_tensor: Normalized image tensor (C, H, W)
            
        Returns:
            Denormalized numpy array (H, W, C) in [0, 1] range
        """
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        
        image_np = image_tensor.cpu().numpy()
        image_np = image_np * std[:, np.newaxis, np.newaxis] + mean[:, np.newaxis, np.newaxis]
        image_np = np.clip(image_np, 0, 1)
        image_np = np.transpose(image_np, (1, 2, 0))
        
        return image_np


    def _load_overlay_image(self, image_id: str, target_height: int, target_width: int) -> Optional[np.ndarray]:
        """
        Load overlay image from the test set and resize to match model input.
        
        Args:
            image_id: Image ID (filename without extension, e.g., "10911")
            target_height: Target height to resize overlay to
            target_width: Target width to resize overlay to
            
        Returns:
            Overlay image as numpy array (H, W, C) in [0, 1] range, or None if not found
        """
        if self.external_test_path is None:
            return None
        
        overlay_path = self.external_test_path / 'OVERLAY' / f"{image_id}.png"
        
        if not overlay_path.exists():
            print(f"[WARNING] Overlay image not found: {overlay_path}")
            return None
        
        try:
            overlay = cv2.imread(str(overlay_path))
            if overlay is None:
                print(f"[WARNING] Failed to load overlay image: {overlay_path}")
                return None
            
            overlay = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)
            overlay = cv2.resize(overlay, (target_width, target_height))
            overlay = overlay.astype(np.float32) / 255.0
            
            return overlay
        except Exception as e:
            print(f"[WARNING] Error loading overlay image {overlay_path}: {e}")
            return None
 

    def generate_gradcam(
        self,
        image_tensor: torch.Tensor,
        class_idx: int,
        image_name: str,
        output_dir: str,
        overlay_image: Optional[np.ndarray] = None,
        ground_truth_label: str = ""
    ) -> Dict[str, float]:
        """
        Generate Grad-CAM visualization using pytorch-grad-cam library.
        
        Args:
            image_tensor: Input image tensor
            class_idx: Target class index for Grad-CAM
            image_name: Name of the image for saving
            output_dir: Directory to save output
            overlay_image: Optional overlay image to use
            ground_truth_label: Ground truth label for visualization
        """
        start_time = time.time()
        self.model.eval() 

        try:
            target_layer = self.model.stages[-1].blocks[-1]
            cam = GradCAM(model=self.model, target_layers=[target_layer])
            targets = [ClassifierOutputTarget(class_idx)]

            with torch.enable_grad():
                grayscale_cam = cam(input_tensor=image_tensor, targets=targets)
            
            grayscale_cam = grayscale_cam[0, :]

            image_np_0_1 = self._denormalize_image(image_tensor.squeeze(0))
            blended_visualization = show_cam_on_image(image_np_0_1, grayscale_cam, use_rgb=True)
        
            original_rgb = (image_np_0_1 * 255).astype(np.uint8)
            overlay_image_rgb = (overlay_image * 255).astype(np.uint8)
            composite = np.hstack([original_rgb, overlay_image_rgb, blended_visualization])
            
            fig = plt.figure(figsize=(10, 5))
            plt.imshow(composite)
            plt.title(f'Grad-CAM Prediction: "{self.class_names[class_idx]}" - Label: "{ground_truth_label}" - {image_name}', fontsize=8)
            plt.axis('off')
            plt.savefig(Path(output_dir) / f"{image_name}_gradcam.png", dpi=150, bbox_inches='tight')
            plt.close(fig)
            
            elapsed_time = time.time() - start_time
            return {
                'image': image_name,
                'method': 'gradcam_library',
                'time': elapsed_time,
                'status': 'success',
                'output_path': str(Path(output_dir) / f"{image_name}_gradcam.png")
            }

        except Exception as e:
            elapsed_time = time.time() - start_time
            print(f"[WARNING] Grad-CAM library failed for {image_name}: {e}")
            return {
                'image': image_name,
                'method': 'gradcam_library',
                'time': elapsed_time,
                'status': 'failed',
                'error': str(e)
            }
    
    def generate_shap(
        self,
        image_tensor: torch.Tensor,
        background_data: torch.Tensor,
        image_name: str,
        output_dir: str,
        stroke_class: int,
        ground_truth_label: str,
    ) -> Dict[str, float]:
        """
        Generate SHAP explanation for a single class using pre-computed attributions.
        
        Args:
            image_tensor: Input image tensor
            background_data: Background data for SHAP explainer
            image_name: Name of the image for saving
            output_dir: Directory to save output
            stroke_class: Target class index (0=Normal, 1=Bleeding, 2=Ischemia)
            ground_truth_label: Ground truth label for visualization
        """
        start_time = time.time()
        self.model.eval()

        try:
            if self.shap_explainer is None:
                print("[INFO] Creating SHAP GradientExplainer with original model...")
                self.shap_explainer = shap.GradientExplainer(
                    model=self.model,
                    data=background_data.to(self.device)
                )

            with torch.enable_grad():
                input_for_shap = image_tensor.clone().detach().requires_grad_(True).to(self.device)
                shap_values_for_all_classes = self.shap_explainer.shap_values(input_for_shap)

            # Extract SHAP values for the target class
            shap_stroke_values = shap_values_for_all_classes[:, stroke_class, :, :]
            # Expand single channel to 3 channels for RGB visualization
            shap_stroke_values = np.repeat(shap_stroke_values[:, :, :, np.newaxis], 3, axis=-1)

            image_np_0_1 = self._denormalize_image(image_tensor.squeeze(0))
            
            shap_plot_values = shap_stroke_values
            pixel_values_plot = np.expand_dims(image_np_0_1, axis=0)

            shap.image_plot(
                shap_values=shap_plot_values,
                pixel_values=pixel_values_plot,
                show=False
            )
            
            fig = plt.gcf()
            predicted_class_name = self.class_names[stroke_class]
            fig.suptitle(f'SHAP Prediction: "{predicted_class_name}" - Label: "{ground_truth_label}" - {image_name}', fontsize=8)

            output_path = Path(output_dir) / f"{image_name}_shap.png"
            plt.savefig(str(output_path), dpi=150, bbox_inches='tight')
            plt.close(fig)

            elapsed_time = time.time() - start_time
            return {
                'image': image_name,
                'method': 'shap_library_single_class',
                'time': elapsed_time,
                'status': 'success',
                'output_path': str(output_path)
            }

        except Exception as e:
            elapsed_time = time.time() - start_time
            print(f"[WARNING] SHAP library failed for {image_name}: {e}")
            return {
                'image': image_name,
                'method': 'shap_library_single_class',
                'time': elapsed_time,
                'status': 'failed',
                'error': str(e)
            }
    
    def visualize(
        self,
        test_loader: DataLoader,
        num_images: int = 10,
        output_dir: str = './xai_visualizations/'
    ):
        """
        Generate XAI visualizations for test images (both normal and stroke cases).
        
        Args:
            test_loader: Test data loader (batch_size=1, shuffle=False)
            num_images: Number of images per class to visualize (10 normal + 10 stroke = 20 total)
            output_dir: Directory to save outputs
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        print(f"\n{'='*80}")
        print(f"XAI Visualization - {self.model_name}")
        print(f"{'='*80}\n")
        
        # Prepare background data for SHAP (use first batch)
        print("[INFO] Preparing background data for SHAP...")
        background_batches = []
        for i, (images, labels, image_id) in enumerate(test_loader):
            background_batches.append(images)
            if len(background_batches) >= 5:  # Use 5 samples as background
                break
        background_data = torch.cat(background_batches, dim=0)
        
        images_processed_normal = 0
        images_processed_stroke = 0
        stroke_images = []
        normal_images = []
        
        print(f"\n[INFO] Processing up to {num_images} normal and {num_images} stroke images from test set...\n")
        
        for batch_idx, (images, labels, image_name) in enumerate(test_loader):
            # Stop if we've reached the target for both classes
            if images_processed_normal >= num_images and images_processed_stroke >= num_images:
                break
            
            images = images.to(self.device)
            
            # Get model predictions
            with torch.no_grad():
                outputs = self.model(images)
                probs = torch.softmax(outputs, dim=1)
                probs_np = probs.cpu().numpy()
                
                # Convert to binary
                binary_preds, p_stroke, stroke_class_idx = self._convert_to_binary(probs_np)
                ground_truth_label = 'Normal' if labels[0].item() == 0 else 'Stroke'
            
            # Process NORMAL predictions
            if binary_preds[0] == 0 and images_processed_normal < num_images:  # Normal prediction
                class_idx = 0  # Explain Normal class

                print(f"[{images_processed_normal + 1}/{num_images}] NORMAL - Processing {image_name[0]}")
                print(f"  → Predicted: {self.binary_names[binary_preds[0]]}")
                print(f"  → Label: {ground_truth_label}")
                print(f"  → Confidence (Normal): {probs_np[0, 0]:.4f}")
                
                # Load overlay image if available
                overlay_image = self._load_overlay_image(image_name[0], images.shape[-2], images.shape[-1])

                # Generate Grad-CAM for Normal class
                print(f"  → Generating Grad-CAM...")
                gradcam_result = self.generate_gradcam(
                    images, class_idx, image_name[0], output_dir, overlay_image, ground_truth_label
                )
                self.timing_log.append(gradcam_result)
                print(f"     ✓ Grad-CAM completed in {gradcam_result['time']:.4f}s")
                
                # Generate SHAP for Normal class
                print(f"  → Generating SHAP...")
                shap_result = self.generate_shap(
                    images, background_data, image_name[0], output_dir, class_idx,
                    ground_truth_label
                )
                self.timing_log.append(shap_result)
                print(f"     ✓ SHAP completed in {shap_result['time']:.4f}s\n")
                
                normal_images.append({
                    'image_name': image_name[0],
                    'prediction': self.binary_names[binary_preds[0]],
                    'confidence': float(probs_np[0, 0]),
                    'gradcam_time': gradcam_result['time'],
                    'shap_time': shap_result['time']
                })
                
                images_processed_normal += 1
                
                # Free memory
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            
            # Process STROKE predictions
            elif binary_preds[0] == 1 and images_processed_stroke < num_images:  # Stroke prediction
                stroke_class = stroke_class_idx[0]
                
                print(f"[{images_processed_stroke + 1}/{num_images}] STROKE - Processing {image_name[0]}")
                print(f"  → Predicted: {self.binary_names[binary_preds[0]]} (Stroke Type: {self.class_names[stroke_class]})")
                print(f"  → Label: {ground_truth_label}")
                print(f"  → Confidence: {p_stroke[0]:.4f}")
                
                # Load overlay image if available
                overlay_image = self._load_overlay_image(image_name[0], images.shape[-2], images.shape[-1])

                # Generate Grad-CAM
                print(f"  → Generating Grad-CAM...")
                gradcam_result = self.generate_gradcam(
                    images, stroke_class, image_name[0], output_dir, overlay_image, ground_truth_label
                )
                self.timing_log.append(gradcam_result)
                print(f"     ✓ Grad-CAM completed in {gradcam_result['time']:.4f}s")
                
                # Generate SHAP
                print(f"  → Generating SHAP...")
                shap_result = self.generate_shap(
                    images, background_data, image_name[0], output_dir, stroke_class, ground_truth_label
                )
                self.timing_log.append(shap_result)
                print(f"     ✓ SHAP completed in {shap_result['time']:.4f}s\n")
                
                stroke_images.append({
                    'image_name': image_name[0],
                    'stroke_class': self.class_names[stroke_class],
                    'confidence': float(p_stroke[0]),
                    'gradcam_time': gradcam_result['time'],
                    'shap_time': shap_result['time']
                })
                
                images_processed_stroke += 1
                
                # Free memory
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        
        # Save timing log
        log_path = Path(output_dir) / 'xai_timing_log.json'
        with open(log_path, 'w') as f:
            json.dump(self.timing_log, f, indent=2)
        
        # Save stroke images summary
        summary_path = Path(output_dir) / 'stroke_images_summary.json'
        with open(summary_path, 'w') as f:
            json.dump(stroke_images, f, indent=2)
        
        # Save normal images summary
        normal_path = Path(output_dir) / 'normal_images_summary.json'
        with open(normal_path, 'w') as f:
            json.dump(normal_images, f, indent=2)
        
        print(f"\n{'='*80}")
        print(f"XAI Visualization Complete!")
        print(f"{'='*80}")
        print(f"\n[SUMMARY]")
        print(f"  Total test images processed: {batch_idx + 1}")
        print(f"  Normal predictions: {images_processed_normal}")
        print(f"  Stroke predictions: {images_processed_stroke}")
        print(f"  Total visualizations: {images_processed_normal + images_processed_stroke}")
        print(f"\n[OUTPUT SAVED]")
        print(f"  Visualizations: {output_dir}")
        print(f"  Timing log: {log_path}")
        print(f"  Stroke summary: {summary_path}")
        print(f"  Normal summary: {normal_path}")
        
        if self.timing_log:
            avg_gradcam_time = np.mean([l['time'] for l in self.timing_log if 'gradcam' in l['method'] and l['status'] == 'success'])
            avg_shap_time = np.mean([l['time'] for l in self.timing_log if 'shap' in l['method'] and l['status'] == 'success'])
            print(f"\n[TIMING STATISTICS]")
            print(f"  Average Grad-CAM time: {avg_gradcam_time:.4f}s")
            print(f"  Average SHAP time: {avg_shap_time:.4f}s")


def main():
    parser = argparse.ArgumentParser(description='Generate XAI visualizations (Grad-CAM and SHAP)')
    parser.add_argument('--model_name', type=str, required=True,
                        help='Model name (e.g., convnext_base)')
    parser.add_argument('--weights_path', type=str, required=True,
                        help='Path to saved model weights (.pth file)')
    parser.add_argument('--num_images', type=int, default=10,
                        help='Number of images to generate explanations for')
    parser.add_argument('--output_dir', type=str, default='./xai_visualizations/',
                        help='Directory to save output visualizations')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device to use (cuda or cpu)')
    parser.add_argument('--num_workers', type=int, default=20,
                        help='Number of data loading workers')
    
    args = parser.parse_args()
    
    # Verify weights file exists
    if not Path(args.weights_path).exists():
        print(f"[ERROR] Weights file not found: {args.weights_path}")
        sys.exit(1)
    
    # Define paths
    external_test_path = 'dataset/Brain_Stroke_CT_Dataset/External_Test'
    
    # Initialize visualizer with external_test_path for overlay loading
    try:
        visualizer = XAIVisualizer(
            model_name=args.model_name,
            weights_path=args.weights_path,
            device=args.device,
            external_test_path=external_test_path
        )
    except Exception as e:
        print(f"[ERROR] Failed to initialize visualizer: {e}")
        sys.exit(1)
    
    # Load test data using custom dataset that returns image IDs
    print("[INFO] Loading test data with image IDs...")
    external_test_path_obj = Path(external_test_path)
    labels_csv = external_test_path_obj / 'labels.csv'
    
    test_images = []
    test_labels = []
    
    if labels_csv.exists():
        import pandas as pd
        df = pd.read_csv(labels_csv)
        for _, row in df.iterrows():
            image_id = str(row['image_id'])
            stroke_label = int(row['Stroke'])
            image_path = external_test_path_obj / 'PNG' / f"{image_id}.png"
            
            if image_path.exists():
                test_images.append(str(image_path))
                test_labels.append(stroke_label)
    
    # Create transform
    import torchvision.transforms as transforms
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])
    
    # Create custom test dataset with IDs
    test_dataset = StrokeCTDatasetWithIDs(test_images, test_labels, transform=transform)
    test_loader = DataLoader(
        test_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True
    )
    
    # Generate visualizations
    visualizer.visualize(
        test_loader=test_loader,
        num_images=args.num_images,
        output_dir=args.output_dir
    )


if __name__ == '__main__':
    main()
