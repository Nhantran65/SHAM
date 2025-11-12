# Phase 4: XAI Visualization Implementation Summary

## 📌 Project Objective

**Phase 4** implements Explainable AI (XAI) visualization techniques to generate visual explanations for stroke classification predictions. This phase focuses purely on **visualization** (no quantitative evaluation yet) using two complementary methods:
- **Grad-CAM**: Generates activation heatmaps
- **SHAP**: Provides pixel-level feature importance

## ✅ Implementation Complete

All requirements from the LLM instructions have been implemented in `visualize_xai.py`:

### ✨ Core Features Implemented

1. **Command-Line Interface** ✓
   - `--model_name`: Model architecture name
   - `--weights_path`: Path to saved weights
   - `--num_images`: Number of images to visualize
   - `--output_dir`: Output directory for visualizations
   - `--device`: CPU/GPU selection
   - `--num_workers`: Data loading workers

2. **Model Management** ✓
   - Load any trained stroke classification model from `timm`
   - Automatic weight loading with device mapping
   - Model set to evaluation mode for inference
   - Supports all 10 trained model architectures

3. **Data Loading** ✓
   - Uses `StrokeCTDataset` class from existing codebase
   - Loads External_Test dataset without shuffling
   - Batch size = 1 for sequential processing
   - Reuses existing `get_dataloaders()` function

4. **Automatic Architecture Detection** ✓
   - Identifies correct target layer for each architecture:
     - ConvNeXt: `stages[-1].blocks[-1]`
     - Swin: `layers[-1].blocks[-1]`
     - ViT: `blocks[-1]`
     - ResNet: `layer4[-1]`
     - DenseNet: `features[-1]`
     - EfficientNet: `blocks[-1]`
     - Others: Graceful defaults

5. **Binary Classification Logic** ✓
   - Converts 3-class output to binary (Stroke/No Stroke)
   - Determines stroke type (Bleeding vs Ischemia) for visualization
   - Targets correct class index for Grad-CAM
   - Only visualizes when prediction is "Stroke" (clinically relevant)

### 🎨 Grad-CAM Implementation ✓

**Function**: `generate_gradcam(image_tensor, class_idx, image_name, output_dir)`

**Features**:
- Uses `grad-cam` library with `GradCAM` class
- Targets the last convolutional block of the model
- Generates activation maps for identified stroke class (Bleeding/Ischemia)
- Normalizes heatmap to [0, 1] range
- Applies JET colormap (red=high, blue=low)
- Creates 3-panel composite visualization:
  - Left: Original grayscale CT scan
  - Middle: Grad-CAM heatmap
  - Right: Blended overlay (50/50 alpha)
- Saves high-quality PNG images
- **Logs processing time for each image**

**Output**: `{image_name}_gradcam.png`

### 📊 SHAP Implementation ✓

**Function**: `generate_shap(explainer, image_tensor, output_dir)`

**Features**:
- Uses `shap.GradientExplainer` for efficient computation
- Automatically creates explainer on first use
- Uses first 5 test images as background data (baseline)
- Computes SHAP values for all 3 classes
- Combines stroke classes: `shap_stroke = shap[1] + shap[2]`
- Visualizes with matplotlib plots
- Uses RdBu_r colormap (red=support stroke, blue=against stroke)
- Includes original image as background
- Adds colorbar for interpretation
- Saves high-quality PNG images
- **Logs processing time for each image**

**Output**: `{image_name}_shap.png`

### 📈 Logging & Tracking ✓

**Automatic Timing Logs**:
```json
{
  "image": "image_0000",
  "method": "gradcam",
  "class": "Bleeding",
  "time": 2.543,
  "status": "success",
  "output_path": "./xai_visualizations/image_0000_gradcam.png"
}
```

**Saved Outputs**:
1. `xai_timing_log.json` - Detailed timing for each visualization
2. `stroke_images_summary.json` - Summary of all processed stroke predictions
3. Average timing statistics printed to console

### 🔄 Processing Pipeline

```
Load Model
    ↓
Load Test Data (batch_size=1, shuffle=False)
    ↓
For Each Image:
    ├─ Forward pass through model
    ├─ Convert 3-class output to binary prediction
    │
    └─ IF Prediction = "Stroke":
        ├─ Determine stroke type (Bleeding/Ischemia)
        ├─ Generate Grad-CAM visualization (log timing)
        ├─ Generate SHAP visualization (log timing)
        └─ Save both visualizations + metadata
    │
    └─ IF Prediction = "No Stroke":
        └─ Count but don't visualize (efficiency)
    
Save Summary Statistics & Timing Log
```

## 📁 Output Structure

```
./xai_visualizations/  (or custom --output_dir)
│
├── image_0000_gradcam.png        # Original | Heatmap | Blended
├── image_0000_shap.png           # SHAP explanation overlay
├── image_0001_gradcam.png
├── image_0001_shap.png
├── image_0002_gradcam.png
├── image_0002_shap.png
│
├── xai_timing_log.json           # Per-image timing details
│   ├── Grad-CAM times
│   ├── SHAP times
│   └── Success/failure status
│
└── stroke_images_summary.json    # Summary statistics
    ├── Image names
    ├── Stroke type (Bleeding/Ischemia)
    ├── Confidence scores
    └── Individual timing metrics
```

## 🚀 Quick Start

### Minimal Command
```bash
uv run visualize_xai.py \
    --model_name convnext_base \
    --weights_path ./weights/convnext_base_best.pth \
    --num_images 10
```

### Full Featured Command
```bash
uv run visualize_xai.py \
    --model_name convnext_base \
    --weights_path ./weights/convnext_base_best.pth \
    --num_images 10 \
    --output_dir ./xai_visualizations/ \
    --device cuda \
    --num_workers 4
```

## 📊 Expected Performance

| Metric | Value |
|--------|-------|
| Grad-CAM per image | 2-4 seconds |
| SHAP per image | 5-15 seconds |
| Total per image | 7-20 seconds |
| 10 stroke images | 1.5-3 minutes |
| GPU memory usage | 2-4 GB |

## 🔍 Key Technical Details

### 1. Image Denormalization
- Reverses ImageNet normalization for visualization
- Handles both RGB and grayscale images
- Maintains pixel value range [0, 1]

### 2. Colormap Strategy
- **Grad-CAM**: JET colormap (widely recognized for heatmaps)
- **SHAP**: RdBu_r colormap (red/blue represents direction)

### 3. Memory Management
- Automatic GPU cache clearing between images
- Garbage collection after each visualization
- Efficient background data loading (5 samples for SHAP)

### 4. Error Handling
- Graceful failure with detailed error messages
- Continues processing even if individual visualizations fail
- Tracks success/failure status in logs

## 📚 Documentation Provided

1. **XAI_VISUALIZATION_GUIDE.md** (comprehensive, ~400 lines)
   - Detailed XAI concepts
   - Complete usage instructions
   - Architecture-specific details
   - Troubleshooting guide
   - Advanced usage patterns

2. **QUICK_START_XAI.md** (concise reference)
   - One-liner quick start
   - Common use cases
   - Output structure
   - Quick troubleshooting

3. **Code Documentation**
   - Docstrings for all classes and methods
   - Type hints throughout
   - Inline comments for complex logic

## ✅ Requirements Met

| Requirement | Status | Details |
|------------|--------|---------|
| Script named `visualize_xai.py` | ✓ | Created with full implementation |
| Load model and weights | ✓ | Implemented with device mapping |
| Load test data (no shuffle) | ✓ | Uses `get_dataloaders()` with shuffle=False |
| Identify target layer | ✓ | Automatic detection for all architectures |
| Create SHAP explainer | ✓ | GradientExplainer with background data |
| Grad-CAM generation | ✓ | Full implementation with composite output |
| SHAP generation | ✓ | Full implementation with visualization |
| Binary conversion logic | ✓ | Converts 3-class to binary, targets correct stroke type |
| Only visualize "Stroke" predictions | ✓ | Conditional processing based on binary prediction |
| Process timing | ✓ | Automatic timing for each method per image |
| Save visualizations | ✓ | High-quality PNG output |
| Save timing logs | ✓ | JSON format with detailed metrics |
| Command-line arguments | ✓ | All specified arguments implemented |

## 🎯 Design Decisions

1. **Selective Visualization**: Only processes "Stroke" predictions to focus computational resources on clinically relevant cases

2. **Architecture Detection**: Automatically identifies correct target layers rather than requiring manual configuration

3. **Combined Timing**: Logs timing for both methods to enable performance analysis

4. **Memory Efficiency**: Automatic GPU cache clearing prevents memory accumulation

5. **Error Resilience**: Failures in individual visualizations don't stop the entire pipeline

6. **JSON Output**: Structured data format for downstream analysis (Phase 5+)

## 🔄 Integration with Existing Code

The script seamlessly integrates with existing project structure:
- Uses `data_loader.py` `StrokeCTDataset` class
- Uses `get_dataloaders()` function with appropriate parameters
- Compatible with models trained in `train.py`
- Follows project conventions and naming patterns

## 💾 Files Created/Modified

### Created Files
1. ✅ `/root/kiet/first_paper/visualize_xai.py` (491 lines)
   - Main XAI visualization script
   - Fully documented with docstrings
   - Ready for production use

### Documentation Files
2. ✅ `/root/kiet/first_paper/XAI_VISUALIZATION_GUIDE.md` (comprehensive guide)
3. ✅ `/root/kiet/first_paper/QUICK_START_XAI.md` (quick reference)
4. ✅ `/root/kiet/first_paper/PHASE4_IMPLEMENTATION_SUMMARY.md` (this file)

## 🧪 Code Quality

- ✅ No linting errors
- ✅ Type hints throughout
- ✅ Comprehensive docstrings
- ✅ Error handling for edge cases
- ✅ Follows PEP 8 style guidelines
- ✅ Memory-efficient implementations

## 🎓 What Each Component Does

### XAIVisualizer Class

**Initialization**:
- Loads model architecture via `timm`
- Loads trained weights
- Detects appropriate target layer
- Sets up device (GPU/CPU)

**Key Methods**:
- `_identify_target_layer()`: Detects architecture-specific layer
- `_get_target_layer_for_gradcam()`: Returns actual layer module
- `_convert_to_binary()`: Converts 3-class to binary + determines stroke type
- `_denormalize_image()`: Reverses ImageNet normalization
- `generate_gradcam()`: Creates Grad-CAM visualization
- `generate_shap()`: Creates SHAP visualization
- `visualize()`: Main orchestration loop

### Main Workflow

```python
visualizer = XAIVisualizer(model_name, weights_path, device)
visualizer.visualize(test_loader, num_images, output_dir)
```

## 📊 Information Captured

For each stroke image, the script captures:
- Image filename/ID
- Stroke type classification (Bleeding vs Ischemia)
- Prediction confidence
- Grad-CAM processing time
- SHAP processing time
- Output file paths
- Success/failure status
- Error messages (if failed)

## 🔗 Next Steps (Phase 5)

This visualization phase provides the foundation for:
1. **Quantitative XAI Evaluation**: Measure explanation quality
2. **Clinical Validation**: Radiologist review of explanations
3. **Comparative Analysis**: Compare explanations across models
4. **Perturbation Analysis**: Measure sensitivity to image regions

## 🎉 Summary

Phase 4 is **fully implemented** with:
- ✅ Complete Grad-CAM visualization pipeline
- ✅ Complete SHAP explanation pipeline
- ✅ Automatic timing and logging
- ✅ Command-line interface matching all specifications
- ✅ Comprehensive documentation
- ✅ Production-ready error handling
- ✅ Memory-efficient implementation
- ✅ Architecture-agnostic design (works with all trained models)

**Ready to run!** Use the quick start command:
```bash
uv run visualize_xai.py --model_name convnext_base --weights_path ./weights/convnext_base_best.pth --num_images 10
```

---

**Created**: Phase 4 - XAI Visualization Implementation
**Status**: ✅ Complete and Ready for Use
**Documentation**: Comprehensive (500+ lines across 3 docs)
**Code Quality**: Production-Ready
