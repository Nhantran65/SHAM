# Grad-SHAP Quantitative Evaluation Script

## Overview

The `evaluate_grad_shap.py` script provides a complete, self-contained pipeline for quantitatively evaluating Explainable AI (XAI) methods for stroke classification. It implements three explanation techniques:

1. **Grad-CAM**: Gradient-weighted Class Activation Mapping
2. **SHAP**: SHapley Additive exPlanations
3. **Grad-SHAP**: A proposed hybrid method combining Grad-CAM and SHAP

## Features

✅ **Self-Contained**: No dependencies on `visualize_xai.py`  
✅ **Quantitative Evaluation**: Uses Intersection over Union (IoU) metric against ground truth masks  
✅ **Comparative Analysis**: Generates comprehensive side-by-side visualizations  
✅ **Memory Efficient**: Optimized SHAP initialization for GPU constraints  
✅ **JSON & Text Reports**: Detailed results saved in multiple formats  

## Installation

All dependencies are already included in `requirements.txt`. If needed, add SHAP manually:

```bash
uv add shap
```

## Usage

### Basic Command

```bash
uv run evaluate_grad_shap.py \
  --model_name convnext_base \
  --weights_path ./weights/convnext_base_best.pth \
  --data_path ./processed_data \
  --test_data_path ./dataset/Brain_Stroke_CT_Dataset/External_Test \
  --num_images 10 \
  --output_dir ./grad_shap_evaluation/
```

### Command-Line Arguments

| Argument | Type | Required | Default | Description |
|----------|------|----------|---------|-------------|
| `--model_name` | str | Yes | - | Model architecture name (e.g., `convnext_base`, `densenet201`, `vit_base_patch16_224`) |
| `--weights_path` | str | Yes | - | Path to saved model weights (.pth file) |
| `--data_path` | str | Yes | - | Path to `processed_data` directory (for SHAP background) |
| `--test_data_path` | str | Yes | - | Path to `External_Test` directory |
| `--num_images` | int | No | 10 | Number of Stroke images to evaluate |
| `--output_dir` | str | No | `./grad_shap_evaluation/` | Output directory for results |

### Supported Models

- `resnet101`
- `densenet201`
- `inception_v3`
- `tf_efficientnetv2_m.in21k_ft_in1k`
- `convnext_base`
- `regnetx_160`
- `vit_base_patch16_224`
- `swin_base_patch4_window7_224`
- `maxvit_tiny_tf_224`
- `volo_d1_224`

## Directory Structure

### Expected Input Structure

```
External_Test/
├── PNG/           # Test images (PNG format)
├── MASKS/         # Ground truth masks
├── OVERLAY/       # (Optional) Overlay images
└── labels.csv     # Image labels (binary classification)
```

### Output Structure

```
grad_shap_evaluation/
├── {image_id}_comparison.png      # 5-panel comparison (multiple files)
├── evaluation_summary.txt          # Summary table with average IoU scores
└── evaluation_results.json         # Detailed results with individual IoU scores
```

## Understanding the Outputs

### 1. **5-Panel Comparison Images**

Each `{image_id}_comparison.png` contains:

1. **Original Image**: Denormalized CT image
2. **Ground Truth Mask**: Binary mask of stroke region
3. **Grad-CAM**: Gradient-based visualization with IoU score
4. **SHAP**: SHAP value-based explanation with IoU score
5. **Grad-SHAP**: Hybrid method (Grad-CAM × SHAP) with IoU score

### 2. **Evaluation Summary** (`evaluation_summary.txt`)

```
========================================
XAI Method Quantitative Evaluation
========================================
Method         | Average IoU Score
----------------------------------------
Grad-CAM       | 0.XXXX
SHAP           | 0.XXXX
Grad-SHAP      | 0.XXXX
========================================

Total Images Evaluated: N
```

### 3. **Detailed Results** (`evaluation_results.json`)

```json
{
  "model": "convnext_base",
  "num_images_evaluated": 10,
  "grad_cam": {
    "scores": [0.XX, 0.YY, ...],
    "average_iou": 0.XXXX,
    "std_iou": 0.YYYY
  },
  "shap": {...},
  "grad_shap": {...}
}
```

## Methodology

### Grad-CAM Calculation

1. Extract the last residual block of the model as the target layer
2. Compute gradients with respect to feature maps
3. Generate class activation map (224×224 heatmap)
4. Normalize to [0, 1] range

### SHAP Calculation

1. Initialize `GradientExplainer` with background data (16 samples for memory efficiency)
2. Compute SHAP values for the predicted class
3. Average across RGB channels to get 2D heatmap (224×224)
4. Output shape: (1, 3, 224, 224, 3) → (224, 224)

### Grad-SHAP Combination

```python
# Normalize Grad-CAM to [0, 1]
heatmap_gc_norm = (heatmap_gc - min) / (max - min)

# Keep only positive SHAP values and normalize
shap_positive = max(heatmap_s, 0)
heatmap_s_norm = shap_positive / max(shap_positive)

# Element-wise multiplication
heatmap_gs = heatmap_gc_norm * heatmap_s_norm
```

### IoU Metric

1. Normalize heatmap to [0, 1]
2. Threshold at 0.5 to create binary mask
3. Calculate: IoU = |Intersection| / |Union|

## Key Implementation Details

### Memory Optimization

- **Background Data**: Uses only 16 samples (2 batches × 8 samples) instead of full training set
- **Batch Processing**: Processes test images one at a time
- **GPU/CPU Fallback**: Automatically switches to CPU if GPU SHAP initialization fails
- **Garbage Collection**: Calls `gc.collect()` after each image

### Device Handling

- Automatically detects GPU availability (CUDA)
- All tensors moved to appropriate device
- Denormalization occurs on CPU to avoid device mismatch

### Error Handling

- Gracefully skips images with missing ground truth masks
- Handles edge cases (zero heatmaps, empty regions)
- Comprehensive logging with `[INFO]`, `[WARNING]`, `[ERROR]` prefixes

## Performance Notes

### Typical Runtime (per image)

- **Model Loading**: ~5-10 seconds
- **SHAP Initialization**: ~30-60 seconds
- **Grad-CAM**: ~0.5-2 seconds per image
- **SHAP**: ~1-5 seconds per image (depends on model size)
- **Grad-SHAP**: ~0.1 seconds per image (combined)
- **Visualization**: ~1-2 seconds per image

### Total Time for 10 Images

Approximately **5-10 minutes** on modern GPU (RTX 3090 or A100)

### Memory Requirements

- **Model Storage**: 100-350 MB (depending on architecture)
- **GPU Memory**: ~30-40 GB during SHAP initialization
- **Output Storage**: ~2-5 MB per image

## Troubleshooting

### CUDA Out of Memory Error

**Problem**: `torch.OutOfMemoryError: CUDA out of memory`

**Solutions**:
1. Reduce background data size in code (default: 16 samples)
2. Use a smaller model
3. Run on CPU (slower but less memory)

### Missing Ground Truth Masks

**Problem**: Some images skipped with `[SKIP] Ground truth mask not available`

**Solution**: Ensure all test images have corresponding masks in `External_Test/MASKS/` directory

### SHAP Explainer Initialization Fails

**Problem**: `RuntimeError` during SHAP explainer creation

**Solution**: Script automatically retries with CPU background data. No action needed.

## Example Results

```
[1/5] Processing Stroke case
  Image ID: 10007
  Prediction: Bleeding
  Normal prob: 0.0000, Bleeding prob: 1.0000
  Ground truth mask loaded: (224, 224)
  Calculating Grad-CAM...
  Calculating SHAP...
  Calculating Grad-SHAP...
  Calculating IoU scores...
  IoU Grad-CAM: 0.0020
  IoU SHAP: 0.0130
  IoU Grad-SHAP: 0.0000
[INFO] Composite visualization saved to: grad_shap_evaluation/10007_comparison.png
```

## Citation

If you use this script in your research, please cite:

```bibtex
@misc{grad_shap_eval,
  title={Grad-SHAP: Hybrid Explainability for Brain Stroke CT Classification},
  year={2025}
}
```

## License

This script is part of the Brain Stroke CT Classification project and is provided as-is for research purposes.

## Support

For issues or questions:
1. Check the troubleshooting section above
2. Review the console output for error messages
3. Ensure all input paths exist and are correct
4. Verify GPU memory availability
