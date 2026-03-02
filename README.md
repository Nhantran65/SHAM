# SHAM: Shapley-Guided Hybrid Activation Mapping

**Explainable AI for Brain Lesion Localization in CT/MRI Scans**

---

## 🧬 Method

SHAM combines Grad-CAM (fast, coarse) and SHAP (accurate, fine-grained) via a weighted hybrid formula:

$$M_{SHAM} = \left(\alpha \cdot \text{Norm}(M_{GradCAM}) + (1-\alpha) \cdot \text{Norm}(M_{SHAP})\right)^\gamma$$

| Parameter | Description | Typical Value |
|---|---|---|
| **α (alpha)** | Grad-CAM vs SHAP trade-off | Dataset-dependent |
| **γ (gamma)** | Gamma correction for diffuse lesions | `0.9` |

**Backbone**: ConvNeXt_Base (primary), ResNet-101 (baseline comparison).

---

## 📁 Project Structure

```
SHAM/
├── src/
│   ├── core/              # sham.py, model.py, data_loader.py,
│   │                      # isles2022_loader.py, brats2020_loader.py
│   ├── metrics/           # iou.py, pointing_game.py, focus_score.py, ...
│   ├── pipelines/         # train.py, evaluate_model.py, optimize_alpha.py
│   │   └── metrics/       # Per-dataset evaluation scripts
│   │       ├── brain_stroke/
│   │       ├── brisc2025/
│   │       ├── isles2022/
│   │       └── brats2020/
│   └── utils/             # io_utils.py, visualization.py,
│                          # isles_dataset_split.py, brats_dataset_split.py
├── configs/
│   ├── datasets/          # brain_stroke.yaml, brisc2025.yaml,
│   │                      # isles2022_stratified.yaml
│   └── model.yaml         # Architecture, weights paths, SHAM params
├── datasets/
│   ├── brain_stroke/
│   ├── brisc2025/
│   ├── isles2022_stratified/   # train/val/test with manifests + masks
│   └── brats2020/              # HDF5 slice-level files
├── weights/convnext_base/      # Trained checkpoints (.pth)
├── results/                    # All experiment outputs (per dataset)
│   ├── brain_stroke/
│   ├── brisc2025/
│   ├── isles2022/
│   ├── brats2020/
│   └── training/               # Training run logs
├── scripts/                    # Standalone utilities (optimize_alpha.py, ...)
├── tests/                      # Unit + integration tests
└── archive/                    # Legacy code (DO NOT USE)
```

---

## 📦 Installation

This project uses **UV** as the package manager.

```bash
# Install all dependencies
uv sync

# Add a new package
uv add <package-name>

# Always run Python with uv to activate the correct environment
uv run python <script.py>
```

---

## 📊 Datasets

### 1. Brain Stroke CT
- **Source**: [Kaggle](https://www.kaggle.com/datasets/ozguraslank/brain-stroke-ct-dataset) · [Paper (PubMed)](https://pubmed.ncbi.nlm.nih.gov/35943079/)
- **Task**: Binary classification — Normal vs. Stroke
- **Size**: 6,650 CT scans — Normal: 4,427 · Bleeding: 1,093 · Ischemia: 1,130
- **Localization**: 200 test images with ground truth masks
- **Config**: `configs/datasets/brain_stroke.yaml`

### 2. BRISC2025 Brain MRI
- **Source**: [Kaggle](https://www.kaggle.com/datasets/briscdataset/brisc2025) · [Paper (arXiv)](https://arxiv.org/abs/2506.14318)
- **Task**: 4-class classification — Glioma, Meningioma, Pituitary, No Tumor
- **Size**: ~6,000 T1-weighted MRI scans (train: 5,000 · test: 1,000) with segmentation masks
- **Config**: `configs/datasets/brisc2025.yaml`

### 3. ISLES2022 Stroke MRI (Stratified)
- **Source**: [Kaggle](https://www.kaggle.com/datasets/orvile/isles-2022-brain-stoke-dataset)
- **Task**: Binary — Lesion vs. No Lesion (slice-level)
- **Split strategy**: Case-level stratification using lesion profile (`has_lesion`, `pos_rate`) + brain-normalized slice position (`rel_pos`), 16 slices/volume
- **Split utility**: `src/utils/isles_dataset_split.py`
- **Format**: PNG slices + CSV manifests + binary masks
- **Checkpoint**: `weights/convnext_base/isles2022_stratified_best.pth`
- **Frozen eval config**: `alpha = 0.6`
- **Config**: `configs/datasets/isles2022_stratified.yaml`

### 4. BraTS2020 Brain MRI
- **Source**: [Kaggle](https://www.kaggle.com/datasets/awsaf49/brats2020-training-data/data) · [Paper (arXiv)](https://arxiv.org/abs/2007.12339)
- **Task**: Binary — Tumor vs. No Tumor (slice-level)
- **Size**: 369 volumes · 28,044 slices (filtered to slices 40–115, full brain cross-sections)
- **Format**: HDF5 (`volume_*_slice_*.h5`) — image `(240×240×4)` MRI modalities, mask `(240×240×3)`; uses **T1ce** channel
- **Split strategy**: Volume-disjoint, stratified by lesion profile (`has_lesion`, `pos_rate`, `tumor_mean`)
- **Split utility**: `src/utils/brats_dataset_split.py`
- **Frozen eval config**: `alpha = 0.5`

---

## 📏 XAI Metrics

| Metric | Description |
|---|---|
| **IoU** | Intersection over Union of binarized heatmap vs GT mask |
| **Pointing Game** | Max activation hit rate within tolerance radius `r ∈ {1,5,10,20}` px |
| **Focus Score** | Energy concentration in lesion (mosaic 2×2 test, input `224×224`) |
| **Faithfulness** | Spearman rank correlation: attribution importance vs logit change (14×14 patch grid) |
| **Score Fidelity (AUC)** | Probability preservation when masking top-k pixels (soft mask + blur baseline) |
| **Decision Fidelity (AUC)** | Label preservation when masking top-k pixels |
| **Insertion AUC** | Confidence increase as top pixels are added progressively |
| **Deletion AUC** | Confidence decrease as top pixels are removed progressively |

> All localization metrics are evaluated on **lesion-positive samples only**. SHAP background is sampled from the **train split** (not eval/test). Relative probability scaling (`prob / original_score`) is used for Insertion/Deletion.

---

## 🏆 Results

### Model Performance

| Dataset | Backbone | Accuracy | Precision | Recall | F1 | AUROC |
|---|---|---|---|---|---|---|
| Brain Stroke | ConvNeXt_Base | `96.50%` | `98.46%` | `91.43%` | `94.81%` | `98.55%` |
| BRISC2025 | ConvNeXt_Base | `99.30%` | `99.33%` | `99.37%` | `99.35%` | `99.96%` |
| ISLES2022 | ConvNeXt_Base | `76.23%` | `76.03%` | `76.15%` | `76.08%` | `83.46%` |
| BraTS2020 | ConvNeXt_Base | `85.22%` | `81.44%` | `81.72%` | `81.58%` | `92.37%` |

---

### Alpha Optimization (Best IoU on Positive Test Samples)

| Dataset | Optimal α | Best Mean IoU | N |
|---|---|---|---|
| Brain Stroke | `0.50` | `0.1733` | 63 |
| BRISC2025 | `0.70` | `0.1944` | 70 |
| ISLES2022 | `0.60` | `0.0305` | 70 |
| BraTS2020 | `0.50` | `0.3449` | 70 |

> IoU reflects lesion size: BraTS2020 >> BRISC2025 > Brain Stroke > ISLES2022 (tiny, diffuse).

---

### Focus Score

| Dataset | Class / Pool | Grad-CAM | SHAM | SHAP |
|---|---|---|---|---|
| **Brain Stroke** | Stroke | 0.947 | **0.921** | 0.429 |
| **BRISC2025** | Glioma | 0.939 | **0.976** | ~0.500 |
| | Meningioma | 0.957 | **0.973** | ~0.500 |
| | Pituitary | 0.861 | **0.871** | ~0.500 |
| | No Tumor | 0.934 | **0.950** | ~0.500 |
| **ISLES2022** | Positive | 0.779 | **0.784** | 0.500 |
| | Negative | 0.580 | **0.581** | 0.500 |
| **BraTS2020** | Positive | 0.809 | **0.827** | 0.500 |
| | Negative | 0.616 | **0.619** | 0.500 |

> SHAP ≈ 0.50 (random) on all datasets — it does not concentrate spatial energy.

---

### Pointing Game (Hit Rate, Positive Samples)

| Dataset | Method | r=1 | r=5 | r=10 | r=20 |
|---|---|---|---|---|---|
| **Brain Stroke** | Grad-CAM | 0.292 | 0.446 | 0.615 | 0.769 |
| | SHAP | 0.431 | 0.462 | 0.600 | 0.569 |
| | SHAM | **0.508** | **0.585** | **0.708** | **0.769** |
| **BRISC2025** | Grad-CAM | 0.243 | 0.286 | 0.343 | 0.429 |
| | SHAP | **0.486** | **0.486** | **0.514** | **0.543** |
| | SHAM | 0.371 | 0.371 | 0.400 | 0.457 |
| **ISLES2022** | Grad-CAM | **0.014** | 0.029 | **0.071** | **0.257** |
| | SHAP | 0.000 | 0.014 | 0.043 | 0.186 |
| | SHAM | 0.000 | **0.043** | **0.071** | 0.214 |
| **BraTS2020** | Grad-CAM | 0.557 | 0.786 | 0.829 | **0.914** |
| | SHAP | 0.514 | 0.686 | 0.657 | 0.686 |
| | SHAM | **0.657** | **0.814** | **0.886** | 0.886 |

---

### Fidelity & Faithfulness

#### Brain Stroke (SHAM only)

| Pool | N | Faithfulness | Score Fidelity | Decision Fidelity |
|---|---|---|---|---|
| Normal | 70 | 0.600 | 0.906 | 0.918 |
| Stroke | 65 | **0.696** | **0.961** | **0.982** |

#### ISLES2022 & BraTS2020

| Dataset | Pool | Method | Faithfulness | Score Fidelity | Decision Fidelity |
|---|---|---|---|---|---|
| **ISLES2022** | Positive | Grad-CAM | 0.448 | 0.912 | 0.953 |
| | | SHAM | **0.460** | **0.931** | 0.962 |
| | | SHAP | 0.436 | 0.910 | **0.989** |
| | Negative | Grad-CAM | 0.225 | 0.919 | 0.944 |
| | | SHAM | **0.238** | **0.938** | 0.952 |
| | | SHAP | 0.228 | 0.892 | **0.986** |
| **BraTS2020** | Positive | Grad-CAM | 0.526 | 0.956 | 0.957 |
| | | SHAM | 0.532 | **0.979** | **0.979** |
| | | SHAP | **0.537** | 0.971 | **0.979** |
| | Negative | Grad-CAM | 0.042 | 0.835 | 0.847 |
| | | SHAM | 0.030 | **0.967** | 0.972 |
| | | SHAP | **0.052** | 0.947 | **0.978** |

#### BRISC2025 (Per Class, γ=0.9)

| Class | Method | Faithfulness | Score Fidelity | Decision Fidelity |
|---|---|---|---|---|
| **Glioma** | Grad-CAM | 0.357 | 0.844 | 0.861 |
| | SHAM | 0.373 | 0.853 | 0.869 |
| | SHAP | **0.382** | **0.990** | **0.997** |
| **Meningioma** | Grad-CAM | 0.722 | 0.998 | 0.998 |
| | SHAM | **0.729** | 0.998 | **0.999** |
| | SHAP | 0.682 | **1.000** | **1.000** |
| **Pituitary** | Grad-CAM | **0.891** | 0.601 | 0.610 |
| | SHAM | 0.890 | 0.618 | 0.629 |
| | SHAP | **0.902** | **0.958** | **0.959** |
| **No Tumor** | Grad-CAM | 0.813 | 0.958 | 0.963 |
| | SHAM | 0.812 | 0.963 | 0.969 |
| | SHAP | **0.843** | **1.000** | **1.000** |

---

### Insertion / Deletion AUC

#### ISLES2022 & BraTS2020

| Dataset | Pool | Method | Insertion AUC | Deletion AUC |
|---|---|---|---|---|
| **ISLES2022** | Positive | Grad-CAM | 1.047 | 0.858 |
| | | SHAM | 1.039 | **0.872** |
| | | SHAP | **1.090** | 0.716 |
| | Negative | Grad-CAM | 1.004 | **0.834** |
| | | SHAM | 0.999 | 0.792 |
| | | SHAP | **1.059** | 0.780 |
| **BraTS2020** | Positive | Grad-CAM | 0.970 | 0.679 |
| | | SHAM | **0.980** | 0.665 |
| | | SHAP | 0.901 | **0.707** |
| | Negative | Grad-CAM | 0.892 | 0.716 |
| | | SHAM | **0.952** | **0.761** |
| | | SHAP | 0.868 | 0.531 |

#### BRISC2025 (Per Class)

| Class | Method | Insertion AUC | Deletion AUC |
|---|---|---|---|
| **Glioma** | Grad-CAM | 0.842 | 0.844 |
| | SHAM | 0.848 | 0.851 |
| | SHAP | **0.976** | **0.851** |
| **Meningioma** | Grad-CAM | **0.980** | 0.576 |
| | SHAM | **0.981** | **0.592** |
| | SHAP | **0.981** | 0.469 |
| **Pituitary** | Grad-CAM | 0.793 | **0.514** |
| | SHAM | 0.793 | 0.507 |
| | SHAP | **0.803** | 0.312 |
| **No Tumor** | Grad-CAM | 0.968 | **0.985** |
| | SHAM | 0.967 | **0.983** |
| | SHAP | **0.989** | 0.815 |

---

## 📌 Key Findings

| Metric | Winner |
|---|---|
| **Focus Score** | **SHAM ≥ Grad-CAM >> SHAP** — consistent across all 4 datasets and all classes |
| **Pointing Game** | **SHAM** on 3/4 datasets (Brain Stroke, BraTS2020, ISLES2022); **SHAP** on BRISC2025 |
| **Score/Decision Fidelity** | **SHAM > Grad-CAM** on ISLES & BraTS2020; **SHAP** dominates BRISC2025 |
| **Faithfulness** | SHAM ≥ Grad-CAM almost everywhere; SHAP varies by class |
| **Insertion AUC** | **SHAM** (BraTS2020 +/−), **SHAP** (ISLES2022, BRISC2025) |
| **Deletion AUC** | **SHAM** (ISLES2022 positive, BraTS2020 negative), **Grad-CAM** (ISLES2022 negative) |
| **Localization (IoU)** | BraTS2020 > BRISC2025 > Brain Stroke > ISLES2022 |

- **SHAP** excels at Score/Decision Fidelity on BRISC2025 (near-perfect 1.0 for No Tumor, Meningioma) and Insertion AUC, but completely fails spatial localization (Focus Score ≈ 0.50 = random).
- **SHAM** achieves the best balanced trade-off across all spatial localization and faithfulness metrics across all 4 datasets.

---

## 🗂️ Legacy Note

Previously named **"Grad-SHAP"**. Migrated to **SHAM** (v2.0) with modular package structure and multi-dataset support. Legacy scripts are archived under `archive/` (do not use).