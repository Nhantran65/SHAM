# SHAM: Shapley-Guided Hybrid Activation Mapping

**Explainable AI for Stroke Lesion Localization in Brain CT Scans**

> **Note**: This project has been refactored from "Grad-SHAP" to "SHAM" with multi-dataset support.

---

## 📌 Quick Start

### Using ConvNeXt_Base on Brain Stroke Dataset

```bash
# 1. Optimize alpha parameter
python src/pipelines/optimize_alpha.py \
  --config configs/datasets/brain_stroke.yaml \
  --model_config configs/model.yaml

# 2. Evaluate SHAM with all 5 metrics
python src/pipelines/evaluate_sham.py \
  --config configs/datasets/brain_stroke.yaml \
  --model_config configs/model.yaml
```

---

## 🧬 SHAM Method

**SHAM (Shapley-Guided Hybrid Activation Mapping for Explainable Stroke Lesion Localization in Brain CT)**

SHAM combines Grad-CAM and SHAP explanations using a weighted non-linear combination:

```
H_SHAM = (α · H_GradCAM^norm + (1 - α) · H_SHAP^norm)^γ
```

Where:
- **α (alpha)**: Optimized mixing parameter (typically ~0.7)
- **γ (gamma)**: Gamma correction factor (0.9) for diffuse lesions
- **H^norm**: Min-max normalized heatmaps [0, 1]

---

## 📊 Datasets

### 1. Brain Stroke CT Dataset (PubMed)
- **Source**: [PubMed Article](https://pubmed.ncbi.nlm.nih.gov/35943079/)
- **Total**: 6,650 CT scans
- **Classes**: Normal (4,427), Bleeding (1,093), Ischemia (1,130)
- **Test Set**: 200 images with Ground Truth masks + overlays

### 2. BRISC2025 Dataset
- **Source**: [Kaggle](https://www.kaggle.com/datasets/briscdataset/brisc2025)
- **Status**: To be downloaded and integrated
- **Features**: Brain stroke images with masks

---

## 🏆 Best Model: ConvNeXt_Base

**Performance on Brain Stroke Dataset:**
- **Accuracy**: 96.50%
- **Precision**: 98.46%
- **Recall**: 91.43%
- **F1-Score**: 94.81%
- **AUROC**: 98.55%

---

## 📏 XAI Evaluation Metrics

1. **IoU (Intersection over Union)**: Localization accuracy
2. **Pointing Game**: Max activation hit rate
3. **Faithfulness Correlation**: Attribution reliability
4. **Insertion & Deletion AUC**: Pixel importance ranking
5. **Focus Score**: Attention concentration on lesions

---

## 📁 Project Structure

```
SHAM/
├── configs/              # Dataset and model configurations
├── datasets/             # Brain Stroke & BRISC2025 datasets
├── src/                  # Source code
│   ├── core/            # Model, data loader, SHAM algorithm
│   ├── metrics/         # 5 XAI metrics
│   ├── utils/           # Visualization, I/O utilities
│   └── pipelines/       # Training & evaluation scripts
├── weights/              # Model weights (ConvNeXt_Base)
├── results/              # Experiment results per dataset
└── scripts/              # Automation scripts
```

---

## 🚀 Workflows

### Train ConvNeXt_Base on New Dataset

```bash
python src/pipelines/train.py \
  --config configs/datasets/brisc2025.yaml \
  --model_config configs/model.yaml \
  --epochs 50
```

### Optimize SHAM Alpha Parameter

```bash
python src/pipelines/optimize_alpha.py \
  --config configs/datasets/brain_stroke.yaml \
  --num_images 50
```

### Full Evaluation (All 5 Metrics)

```bash
python src/pipelines/evaluate_sham.py \
  --config configs/datasets/brain_stroke.yaml \
  --output_dir results/brain_stroke/convnext_base/sham_metrics
```

### Cross-Dataset Comparison

```bash
python scripts/generate_comparison_report.py \
  --datasets brain_stroke brisc2025
```

---

## 📦 Installation

```bash
# Create virtual environment
python3 -m venv .venv
source .venv/bin/activate  # On Linux/Mac

# Install dependencies
pip install -r requirements.txt

# Or use uv (faster)
uv sync
```

### Dependencies

- PyTorch >= 2.0
- timm (models)
- pytorch-grad-cam
- shap
- albumentations
- opencv-python
- matplotlib, pandas, numpy, scikit-learn
- PyYAML (for configs)

---

## 📖 Documentation

- **[formulas.md](formulas.md)**: Mathematical formulas for SHAM and metrics
- **[configs/README.md](configs/README.md)**: Configuration file guide
- **[datasets/README.md](datasets/README.md)**: Dataset setup instructions

---

## 🔬 Research

**Method**: SHAM (Shapley-Guided Hybrid Activation Mapping)

**Key Features**:
- Combines complementary strengths of Grad-CAM (localization) and SHAP (fine-grained attribution)
- Data-driven alpha optimization via IoU maximization
- Gamma correction (^0.9) for diffuse stroke lesions
- Comprehensive 5-metric evaluation framework

**Advantages over Grad-CAM/SHAP alone**:
- ✅ Better IoU scores on stroke localization
- ✅ Higher pointing game accuracy
- ✅ More faithful attributions
- ✅ Balanced coverage and precision

---

## 📝 Citation

If you use SHAM in your research, please cite:

```bibtex
@article{sham2025,
  title={SHAM: Shapley-Guided Hybrid Activation Mapping for Explainable Stroke Lesion Localization in Brain CT},
  author={Your Name},
  journal={TBD},
  year={2025}
}
```

---

## 📧 Contact

For questions or collaborations, please open an issue or contact [your email].

---

## 🗂️ Legacy Note

This project was previously named "Grad-SHAP". All code and documentation have been updated to "SHAM" (Shapley-Guided Hybrid Activation Mapping) for clarity and publication.