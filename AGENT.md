# SHAM Project Context for Agents

> **File Status**: Active / Living Document
> **Last Update**: 2026-02-03 (Post-BRISC2025 Evaluation)
> **Purpose**: Provides critical context, architecture, and workflow for AI agents working on this project.

## 1. Project Overview
**Name**: SHAM (Shapley-Guided Hybrid Activation Mapping)
**Goal**: Explainable AI (XAI) for medical image analysis - Brain lesion localization in CT/MRI scans.
**Core Innovation**: Combines **Grad-CAM** (fast, coarse) and **Shapley Values** (accurate, fine-grained) using a hybrid approach.

### Core Formula
$$M_{SHAM} = \alpha \cdot \text{Norm}(M_{GradCAM}) + (1-\alpha) \cdot \text{Norm}(M_{SHAP})$$
- $\alpha$: Hyperparameter controlling the trade-off (optimized on validation set).
- Model: **ConvNeXt_Base** (current best performer).

## 2. Project Structure (Refactored v2.0)
The project has been migrated from a flat script structure to a modular package.

```
SHAM/
├── src/                    # Source Code
│   ├── core/              # Core Logic (sham.py, model.py, data_loader.py)
│   ├── metrics/           # XAI Metrics (iou.py, pointing_game.py, etc.)
│   ├── pipelines/         # Execution Scripts (optimize_alpha.py, evaluate_sham.py)
│   └── utils/             # Utilities (io_utils.py, visualization.py)
├── configs/               # YAML Configs (Hydra-style)
│   ├── datasets/          # brain_stroke.yaml, brisc2025.yaml
│   └── model.yaml         # Model architecture & params
├── datasets/              # Data Storage
│   ├── brain_stroke/      # Brain CT (Binary: Normal vs Stroke)
│   └── brisc2025/         # Brain MRI (4-class: Glioma, Meningioma, Pituitary, No Tumor)
├── tests/                 # Test Suite (Unit + Integration)
└── archive/               # Legacy code backup (DO NOT USE)
```

## 3. Package Management (UV)
This project uses **UV** as the package manager for faster dependency resolution.

### Common Commands:
```bash
# Install dependencies
uv sync

# Add a new package
uv add <package-name>

# Run Python scripts
uv run python <script.py>

# Run tests
uv run python tests/run_tests.py
```

**Note**: Always use `uv run` instead of plain `python` to ensure correct virtual environment activation.

## 4. Key Workflows

### A. Training (Fine-tuning)
*   **Script**: `src/pipelines/train.py`
*   **Goal**: Finetune ConvNeXt on target dataset (e.g., BRISC2025).
*   **Output**: Best weights `.pth`.

### B. Alpha Optimization
*   **Script**: `src/pipelines/optimize_alpha.py`
*   **Goal**: Find best $\alpha$ maximizing IoU on Validation set.
*   **Input**: Trained weights, Validation dataset.

### C. Evaluation (XAI Metrics)
*   **Scripts**: 
    - `src/pipelines/metrics/pointing_game_sham.py` - Pointing Game metric
    - `src/pipelines/metrics/evaluate_focus_score_brisc.py` - Focus Score metric
*   **Metrics**:
    1.  **IoU**: Intersection over Union (Localization accuracy).
    2.  **Pointing Game**: Hit/Miss on lesion.
    3.  **Focus Score**: Energy concentration in lesion.
    4.  **Faithfulness**: Correlation with model drop.
    5.  **Insertion/Deletion**: AUC scores.

## 5. Current Status

### Model Performance
- **Brain Stroke Dataset** (Binary Classification):
    - Model Finetuned (ConvNeXt_Base)
    - Optimal Alpha: **0.5** (IoU-based)
    
- **BRISC2025 Dataset** (4-class MRI):
    - Model Finetuned (Acc: 98.50%, F1: 98.61%)
    - Optimal Alpha: **0.70** (IoU: 0.177)
    - Note: Results accepted despite background bias (user decision).

### Latest Evaluation Results (BRISC2025, Feb 2026)

#### Pointing Game (Radius: 10px, N=100)
- **Grad-CAM**: 44.00% hit rate
- **SHAP**: 54.00% hit rate  
- **SHAM**: 48.00% hit rate

#### Focus Score (70 samples/class, 4 classes)
| Method   | Glioma | Meningioma | No Tumor | Pituitary |
|----------|--------|------------|----------|-----------|
| Grad-CAM | 0.9402 | 0.9538     | 0.9389   | 0.8603    |
| SHAP     | 0.4999 | 0.5001     | 0.0000   | 0.5002    |
| **SHAM** | **0.9700** | **0.9653** | **0.9558** | **0.8673** |

**Key Findings**:
- SHAM consistently outperforms Grad-CAM and SHAP in Focus Score across all classes
- SHAP shows poor performance on `no_tumor` class (0.0000) due to model output quirks
- Pituitary class shows lower Focus Score (~0.86-0.87) compared to other tumor types

### Testing
- **Status**: 100% Pass (26/26 tests)
- **Coverage**: Core logic, metrics, and pipeline integration

## 6. Next Tasks
1.  ✅ **BRISC2025 Evaluation**: Completed (Pointing Game + Focus Score)
2.  **Cross-Dataset Analysis**: Compare Brain Stroke (CT) vs BRISC2025 (MRI) results
3.  **Paper Preparation**: Compile results for publication
4.  **Additional Metrics**: Faithfulness, Insertion/Deletion (if needed)

## 7. Important Notes for Agents
- **Path Handling**: Use `PROJECT_ROOT` relative paths. Do not hardcode absolute paths.
- **Configs**: Always use `load_config()` from `src.utils.io_utils`. Do not assume default values in code.
- **Package Manager**: Use `uv run` for all Python executions, `uv add` for dependencies.
- **Testing**: Before large changes, run `uv run python tests/run_tests.py` to ensure no regression.
- **Metric Logic**: 
    - IoU handles cases where heatmap is constant (returns 0.0 or 1.0 depending on threshold)
    - Focus Score evaluates attention concentration via mosaic images (2 targets + 2 noise)
    - Pointing Game uses tolerance radius (10px standard) for hit detection
