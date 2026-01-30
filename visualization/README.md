# Visualization Scripts

This folder contains **simplified scripts** for generating **demo visualizations** and **paper figures**.

## 🎨 Purpose

These scripts are optimized for:
- Quick generation of high-quality visualizations
- Creating figures for papers and presentations
- Demos without extensive batch processing
- Single representative examples per class

## 📄 Scripts

### `focus_score_viz.py`
**Purpose**: Generate Focus Score flow diagrams (Mosaic → Heatmap → Equation)  
**Features**:
- ✅ Simple: Generates **1 visualization per class** (Normal + Stroke)
- ✅ Fixed alpha = 0.5 (standard Grad-SHAP blending)
- ✅ High-quality output (300 DPI) for publications
- ✅ Clean flow diagram layout with annotations

**Usage**:
```bash
python focus_score_viz.py \
  --model_name convnext_base \
  --weights_path weights/convnext_base.pth \
  --data_path processed_data \
  --test_data_path dataset/External_Test \
  --output_dir ./paper_figures/
```

**Output**:
- `focus_score_flow_normal.png` - Normal class visualization
- `focus_score_flow_stroke.png` - Stroke class visualization

---

### `fidelity_viz.py`
**Purpose**: Generate Faithfulness and Fidelity metric visualizations  
**Features**:
- ✅ Simple evaluation on 50 images (default)
- ✅ Fixed alpha = 0.5
- ✅ No confidence filtering
- ✅ Bar plots and summary visualizations

**Usage**:
```bash
python fidelity_viz.py \
  --model_name convnext_base \
  --weights_path weights/convnext_base.pth \
  --data_path processed_data \
  --test_data_path dataset/External_Test \
  --num_images 50 \
  --eval_label all
```

**Output**:
- `faithfulness_bar_advanced.png`
- `score_fidelity_bar_advanced.png`
- `decision_fidelity_bar_advanced.png`
- `all_metrics_summary_advanced.png`

---

## 🆚 Visualization vs Evaluation

| Aspect | Visualization Scripts (Here) | Evaluation Scripts (../explainability_metrics/) |
|--------|---------------------------|----------------------------------------|
| **Purpose** | Quick demos, paper figures | Comprehensive experiments |
| **Samples** | 1-50 images | 10-200+ images |
| **Alpha** | Fixed (0.5) | Configurable (0.0-1.0) |
| **Filtering** | None | Confidence-based |
| **Output** | Images only | Images + CSV + Stats |
| **Speed** | Fast | Slower (more thorough) |

---

## 💡 Tips

1. **For paper figures**: Use these visualization scripts with `--output_dir ./paper_figures/`
2. **For presentations**: These generate clean, high-DPI images suitable for slides
3. **For quick checks**: Run with default parameters to verify model behavior
4. **For experiments**: Use scripts in `../explainability_metrics/` instead

---

## 🔗 Related

- Main evaluation scripts: `../explainability_metrics/`
- Visualization examples: `../xai_visualizations/`
- Results: `../results/`
