# Explainability Metrics

This folder contains scripts for **evaluating** XAI methods on the stroke CT classification task.

## 📊 Evaluation Scripts (Advanced - For Experiments)

These scripts are designed for **batch processing** and **comprehensive evaluation** with configurable parameters.

### `focus_score_evaluation.py`
**Purpose**: Evaluate Focus Score metric with multiple samples and configurable alpha  
**Features**:
- ✅ Batch mode: Process multiple mosaic samples per class
- ✅ Configurable `--alpha` parameter (test different Grad-SHAP blending ratios)
- ✅ Confidence filtering via `--min_confidence` (default 0.6)
- ✅ CSV output with detailed statistics (mean ± std)
- ✅ Gamma correction (^0.9) for Grad-SHAP

**Usage**:
```bash
python focus_score_evaluation.py \
  --model_name convnext_base \
  --weights_path weights/convnext_base.pth \
  --data_path processed_data \
  --test_data_path dataset/External_Test \
  --alpha 0.7 \
  --num_samples 20 \
  --min_confidence 0.7
```

---

### `fidelity_evaluation.py`
**Purpose**: Evaluate Faithfulness and Fidelity metrics (correlation-based and AUC-based)  
**Features**:
- ✅ Three metrics: Faithfulness Correlation, Score Fidelity (AUC), Decision Fidelity (AUC)
- ✅ Configurable `--alpha` parameter
- ✅ Confidence filtering to ensure stable results
- ✅ Patch-based perturbation with adaptive grid size
- ✅ Soft masking + blur baseline (advanced techniques)
- ✅ Visualization plots for all metrics

**Usage**:
```bash
python fidelity_evaluation.py \
  --model_name convnext_base \
  --weights_path weights/convnext_base.pth \
  --data_path processed_data \
  --test_data_path dataset/External_Test \
  --num_images 50 \
  --eval_label stroke \
  --alpha 0.5 \
  --min_confidence 0.6
```

---

### `focus_score_comparison.py`
**Purpose**: Direct comparison between Grad-CAM and Grad-SHAP on Focus Score  
**Features**:
- ✅ Side-by-side comparison on the same mosaic image
- ✅ Generates 4 visualizations: normal_gradcam, normal_gradshap, stroke_gradcam, stroke_gradshap
- ✅ Fair comparison (same random seed, same mosaic)

**Usage**:
```bash
python focus_score_comparison.py \
  --model_name convnext_base \
  --weights_path weights/convnext_base.pth \
  --data_path processed_data \
  --test_data_path dataset/External_Test \
  --alpha 0.5
```

---

## 🎯 Other Metrics

### `pointing_game_gradshap.py`
Evaluates whether the max activation pixel falls within the lesion area (with tolerance radii).

### `insertion_deletion_auc_gradshap.py`
Measures Insertion AUC (higher is better) and Deletion AUC (lower is better).

### `focus_score_gradshap.py`
Evaluates Focus Score using mosaic technique to measure attention concentration.

---

## 📝 Output Files

All scripts generate:
- **CSV files**: Detailed numerical results
- **TXT files**: Human-readable summaries
- **PNG files**: Visualization plots
- **Results folder**: Organized by experiment name

---

## 💡 Tips

1. **Use `--eval_label stroke`** when evaluating on stroke images only for more targeted metrics
2. **Adjust `--min_confidence`** threshold based on your dataset quality
3. **Test multiple `--alpha` values** (0.3, 0.5, 0.7) to find optimal Grad-SHAP blending
4. **Use higher `--num_samples`** (50+) for stable statistics in publications
