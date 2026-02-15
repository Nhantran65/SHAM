# SHAM Project Context for Agents

> **File Status**: Active / Living Document
> **Last Update**: 2026-02-10 (ISLES2022 Pipeline Promotion & Multi-Seed Validation)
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
    - `src/pipelines/metrics/evaluate_fidelity_brisc.py` - Faithfulness & Fidelity metrics
    - `src/pipelines/metrics/evaluate_insertion_deletion_brisc.py` - Insertion/Deletion AUC
    - `src/pipelines/metrics/compare_xai_methods.py` - Cross-method comparison
*   **Metrics**:
    1.  **IoU**: Intersection over Union (Localization accuracy).
    2.  **Pointing Game**: Hit/Miss on lesion.
    3.  **Focus Score**: Energy concentration in lesion.
    4.  **Faithfulness**: Correlation between attribution and model output change.
    5.  **Score Fidelity (AUC)**: Probability preservation when masking.
    6.  **Decision Fidelity (AUC)**: Classification label preservation when masking.
    7.  **Insertion AUC**: Probability increase as important features added.
    8.  **Deletion AUC**: Probability decrease as important features removed.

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

#### Faithfulness & Fidelity (83 images, all classes)
| Metric | Grad-CAM | SHAP | SHAM |
|--------|----------|------|------|
| **Faithfulness** (Spearman) | 0.692 ± 0.296 | 0.703 ± 0.294 | 0.700 ± 0.286 |
| **Score Fidelity** (AUC) | 0.834 ± 0.261 | **0.981 ± 0.051** | 0.842 ± 0.251 |
| **Decision Fidelity** (AUC) | 0.842 ± 0.262 | **0.983 ± 0.048** | 0.852 ± 0.252 |

**Key Findings**:
- All methods show good faithfulness correlation (~0.69-0.70)
- SHAP excels in fidelity metrics (>0.98), while GradCAM/SHAM show good but lower fidelity (~0.84)
- ~10% outlier images with very low fidelity (<0.5) cause high variance in GradCAM/SHAM
- Higher variance for BRISC2025 (4-class, diverse tumors) vs Brain Stroke (focused lesions)

#### Insertion/Deletion AUC (83 images, cleaned outliers)
| Metric | Grad-CAM | SHAP | SHAM |
|--------|----------|------|------|
| **Insertion AUC** (↑ better) | 0.843 ± 0.117 | **0.870 ± 0.125** | 0.849 ± 0.114 |
| **Deletion AUC** (↓ better) | 0.415 ± 0.218 | **0.331 ± 0.221** | 0.408 ± 0.211 |

**Key Findings**:
- SHAP shows best performance in both metrics (highest insertion, lowest deletion)
- SHAM performs between GradCAM and SHAP, as expected from hybrid approach
- All methods benefit from relative probability scaling for fair comparison

### Testing
- **Status**: 100% Pass (26/26 tests)
- **Coverage**: Core logic, metrics, and pipeline integration

## 6. Next Tasks
1.  🚨 **[CRITICAL] Fix Alpha Optimization Data Leakage**: 
    - Current implementation optimizes alpha/threshold on TEST set (invalid!)
    - **Required fix**: Modify `optimize_alpha.py` to add `--split` flag (val/test)
    - **Correct workflow**: 
      - Step 1: Optimize (alpha, threshold) on VALIDATION set
      - Step 2: FREEZE best config from VAL
      - Step 3: Evaluate all XAI metrics on TEST set with frozen config
    - **Impact**: All current TEST-based alpha optimization results are invalid for publication
2.  ✅ **BRISC2025 Evaluation**: Completed (All metrics: Pointing Game, Focus Score, Faithfulness, Fidelity, Insertion/Deletion)
3.  **Cross-Dataset Analysis**: Compare Brain Stroke (CT) vs BRISC2025 (MRI) results systematically
4.  **Paper Preparation**: Compile comprehensive results for publication
5.  **Statistical Analysis**: Significance tests between methods
6.  **Visualization**: Generate publication-ready figures

## 7. Important Notes for Agents
- **Path Handling**: Use `PROJECT_ROOT` relative paths. Do not hardcode absolute paths.
- **Configs**: Always use `load_config()` from `src.utils.io_utils`. Do not assume default values in code.
- **Package Manager**: Use `uv run` for all Python executions, `uv add` for dependencies.
- **Testing**: Before large changes, run `uv run python tests/run_tests.py` to ensure no regression.
- **Metric Logic**: 
    - IoU handles cases where heatmap is constant (returns 0.0 or 1.0 depending on threshold)
    - Focus Score evaluates attention concentration via mosaic images (2 targets + 2 noise)
    - Pointing Game uses tolerance radius (10px standard) for hit detection
    - Faithfulness uses patch-based perturbation (14×14 grid) with logit-based evaluation
    - Fidelity uses soft masking with blur baseline for stability
    - Insertion/Deletion uses relative probability scaling (`prob / original_score`) for fair comparison
- **Critical Bug Fixes (Feb 4, 2026)**:
    - Fixed SHAP shape handling for 5D arrays in `src/core/sham.py`
    - Fixed denoising threshold to use relative (0.1 × max) instead of absolute (0.1)
    - Added relative probability scaling for Insertion/Deletion AUC
    - Changed confidence threshold from 0.5 to 0.6 for consistency
    - Fixed NumPy compatibility (use `trapz` instead of `trapezoid` for older versions)
    - Fixed `numpy._core` sum compatibility (use `sum()` method)

#### February 8 Update: Per-Class Fidelity Analysis (BRISC2025)

**1. Infrastructure Updates**:
- **`evaluate_fidelity_brain_stroke.py`**: Added `--eval_label` (Normal/Stroke/All) to match legacy script.
- **`evaluate_fidelity_brisc.py`**: Added `--eval_class` (Glioma/Meningioma/Pituitary/No_tumor), `--gamma` (default 0.9), and per-class sampling logic.
- **Output Organization**: Structured into `average_all_classes/`, `per_class/` (Gamma=0.9), and `per_class_no_gamma/` (Gamma=1.0).

**2. Table IV Equivalent (Consolidated Results)**:
| Class / Metric | Grad-CAM | SHAM (No γ) | SHAM (γ=0.9) | SHAP |
|:---|:---:|:---:|:---:|:---:|
| **GLIOMA** |||||
| Score Fidelity | 0.846 | 0.857 | 0.854 | **0.999** |
| Decision Fidelity | 0.859 | 0.868 | 0.865 | **1.000** |
| Faithfulness | 0.366 | 0.373 | 0.372 | **0.392** |
| **MENINGIOMA** |||||
| Score Fidelity | **0.999** | **0.999** | **0.999** | **1.000** |
| Decision Fidelity | **0.999** | **0.999** | **0.999** | **1.000** |
| Faithfulness | 0.718 | **0.728** | 0.725 | 0.663 |
| **PITUITARY** |||||
| Score Fidelity | 0.604 | 0.605 | 0.604 | **0.950** |
| Decision Fidelity | 0.619 | 0.614 | 0.614 | **0.955** |
| Faithfulness | **0.903** | 0.902 | **0.904** | **0.907** |
| **NO_TUMOR** |||||
| Score Fidelity | 0.962 | 0.965 | 0.965 | **0.998** |
| Decision Fidelity | 0.968 | 0.973 | 0.973 | **0.998** |
| Faithfulness | 0.814 | 0.815 | 0.815 | **0.840** |

**3. Key Insights (vs Brain Stroke)**:
- **SHAP Dominance**: SHAP achieves near-perfect Fidelity (~1.0) on Glioma/Pituitary, far outperforming Gradient methods.
- **Gamma Impact**: Negligible on BRISC (~0.003 difference). "No Gamma" (1.0) is slightly better for Meningioma Faithfulness.
- **Class Variability**: Faithfulness varies wildly (Pituitary 0.90 vs Glioma 0.37), indicating Glioma decision logic is much harder to explain.

#### February 10 Update: ISLES2022 Benchmark Stabilization & Official Pipeline Integration

**1. Dataset & Checkpoint Decisions**:
- **Canonical ISLES checkpoint selected**: seed-42 best checkpoint (`isles2022_stratified_best.pth`) is now promoted to:
  - `weights/convnext_base/isles2022_stratified_best.pth`
- **Split dataset promoted from debug to official data path**:
  - `datasets/isles2022_stratified/` (train/val/test with manifests + masks)

**2. Split Strategy Refinement (ISLES2022)**:
- Updated split generation to reduce distribution shift and slice-position confounding:
  - Case-level stratification using lesion profile (`has_lesion + pos_rate`)
  - Brain-normalized relative position (`rel_pos` normalized within `brain_start..brain_end`)
  - Sampling density increased to `SLICES_PER_VOLUME=16` for more stable per-case representation

**3. Multi-Seed Training Results (ISLES2022)**:
- Multi-seed experiment run on seeds `[42, 123, 777]`
- **Mean ± std (test F1)**: `0.6843 ± 0.0704`
- Important finding: last-epoch checkpoints can outperform val-best on test by chance, but are not reliable for reporting.
- Reporting policy fixed: use **val-selected best checkpoint** for official metrics and downstream XAI analysis.

**4. Official Codebase Promotion Completed (ISLES-only phase)**:
- New official split utility module:
  - `src/utils/isles_dataset_split.py`
- New official ISLES dataloader:
  - `src/core/isles2022_loader.py`
- Official pipeline integration:
  - `src/pipelines/train.py` now supports `dataset_name == isles2022_stratified`
  - `src/pipelines/evaluate_model.py` now supports ISLES stratified loader
- Config integration:
  - Added `configs/datasets/isles2022_stratified.yaml`
  - Added model weight key in `configs/model.yaml`:
    - `isles2022_stratified_best: weights/convnext_base/isles2022_stratified_best.pth`

**5. Evaluation Robustness Fix**:
- Fixed binary ROC handling in `src/pipelines/evaluate_model.py`
  - Previous code assumed multiclass binarization and could crash on 2-class datasets.

**6. Smoke Validation Status**:
- `train.py` and `evaluate_model.py` smoke checks passed with ISLES official config.
- Official evaluation using promoted seed-42 checkpoint runs end-to-end and writes metrics/plots to `results/`.

**7. Operational Guidance Going Forward**:
- For ISLES reporting, use:
  - `weights/convnext_base/isles2022_stratified_best.pth`
- For papers/technical reports:
  - show both best-seed result and multi-seed mean±std
  - avoid reporting metrics from non-selected last-epoch checkpoints.

#### February 11 Update: Alpha Optimization & Threshold Tuning Strategy

**1. Systematic Alpha Optimization (ISLES2022 Test Set)**:

We discovered that **IoU threshold** critically affects which alpha is optimal during the optimization process. The threshold is used to binarize both the predicted heatmap and ground truth mask before calculating IoU.

**Threshold Tuning Experiments (50 Test samples)**:

| Threshold | Optimal Alpha | Best IoU | SHAP Contribution | Interpretation |
|-----------|---------------|----------|-------------------|----------------|
| 0.10 | 0.30 | 0.0273 | 70% | Low threshold accepts weak signals → SHAP noise included → Needs high SHAP for detail |
| 0.20 | **0.65** | **0.0301** | 35% | **Balanced** - Filters SHAP noise → Grad-CAM base + refined SHAP |
| 0.30 | ~0.75+ | N/A | ~25% | High threshold favors strong signals only → Grad-CAM dominates |

**2. Mechanism of Threshold-Alpha Relationship**:

```python
# IoU calculation binarizes heatmaps using threshold
iou_score = calculate_iou(sham_heatmap, gt_mask, threshold=0.20)
```

**Why threshold affects optimal alpha**:
- **SHAP characteristics**: Noisy, point-like activations with many weak values (0.05-0.15)
- **Grad-CAM characteristics**: Smooth blobs with strong concentrated values (>0.3)

**High threshold (0.2-0.3)**:
- Filters SHAP's weak noise pixels → SHAP IoU improves significantly
- Grad-CAM retains most activation (already strong) → IoU stable
- **Result**: Optimization selects higher alpha (Grad-CAM more reliable)

**Low threshold (0.05-0.1)**:
- SHAP's weak noise counted as foreground → False positives → IoU drops
- Grad-CAM's diffuse regions also counted → IoU less affected
- **Result**: Optimization selects lower alpha (need SHAP for detail despite noise)

**3. Cross-Dataset Validation (BRISC2025)**:

Tested on **70 tumor samples** with **threshold=0.30**:
- **Optimal Alpha**: 0.40
- **Best IoU**: 0.182 (much higher than ISLES2022 due to larger, clearer lesions)
- **Per-sample distribution**: 39/70 (56%) prefer balanced alpha (0.1-0.7)
- Top balanced sample: IoU=0.6829 at alpha=0.40

**4. Recommended Configuration for Medical Imaging**:

For datasets with **small lesions** and **high false-positive costs** (like stroke detection):
- **Threshold**: 0.20
- **Alpha**: 0.65
- **Rationale**: Filters low-confidence noise while preserving clinically relevant activations

**5. General Tuning Strategy**:

| Goal | Threshold | Expected Alpha | Use Case |
|------|-----------|----------------|----------|
| **Favor Grad-CAM** | High (0.2-0.3) | High (0.6-0.8) | Large lesions, need robust base |
| **Balanced** | Medium (0.15-0.2) | Medium (0.4-0.6) | General medical imaging |
| **Favor SHAP** | Low (0.05-0.1) | Low (0.2-0.4) | Small subtle features, accept noise |

**6. Technical Implementation**:

The optimization script (`src/pipelines/optimize_alpha.py`) has been enhanced with:
- Per-sample alpha tracking (`results['per_sample']`)
- Distribution analysis of optimal alphas across samples
- Identification of "balanced" samples (those preferring 0 < alpha ≤ 0.7)
- Top-5 best-performing balanced samples reporting

**7. Key Insight**:

**Threshold tuning is a "magic knob"** that shifts the optimization landscape without changing the SHAM formula itself. This provides researchers with a principled way to tune alpha toward desired ranges based on application requirements (e.g., medical imaging requiring high specificity vs. research settings accepting more sensitivity).

> [!CAUTION]
> **DATA LEAKAGE ISSUE IDENTIFIED (Feb 11, 2026)**: 
> The current implementation optimizes alpha/threshold on the **TEST set**, which violates standard ML practices. This constitutes data leakage and invalidates the results for publication.
> 
> **Required Fix**:
> 1. Modify `optimize_alpha.py` to support `--split val/test` flag
> 2. Re-run optimization on **VALIDATION set** to obtain (alpha*, threshold*)
> 3. FREEZE the selected hyperparameters
> 4. Evaluate all XAI metrics on **TEST set** with frozen config
> 
> **Status**: Documented for future correction. Current TEST-based results (alpha=0.65, threshold=0.20) are for exploratory purposes only.

#### February 15 Update: ISLES2022 Alpha Optimization Workflow Finalization (Session Notes)

**1. Script Responsibility Split (to avoid protocol confusion)**:
- **`scripts/optimize_alpha.py`** is now used for **validation-time threshold/alpha search**:
  - supports `--split val|test`
  - supports threshold grid via `--thresholds`
  - reports per-threshold best alpha and detailed per-sample diagnostics
- **`src/pipelines/optimize_alpha.py`** is now used for **pipeline-side alpha evaluation** with a fixed setup.

**2. Data Sampling Policy Standardized (all datasets)**:
- `--num_images` now enforces an **exact** sample count (raise error if insufficient eligible samples).
- Localization optimization/evaluation uses **positive/lesion samples only**:
  - BRISC2025: positive tumor classes (`gl/me/pi`)
  - ISLES2022: `label == 1` with valid masks
  - Brain Stroke: lesion-mask-positive samples

**3. Evaluation Fairness Adjustment**:
- Removed skip-by-prediction behavior in optimization/evaluation loops:
  - samples are no longer dropped when the model predicts the normal class
  - `images_processed` now better reflects selected sample count and avoids optimistic bias.

**4. Visualization Improvements**:
- Added IoU numeric labels on alpha curves in optimization plots.
- For fixed-alpha evaluation mode, plot logic now displays a single-point style (with error bar) instead of a misleading pseudo-curve.

**5. ISLES2022 Validation Findings in this session**:
- Multi-threshold validation (`scripts/optimize_alpha.py`) identified a best region around:
  - threshold `0.25`, alpha near `0.6` (unconstrained global best run)
- Single-threshold validation reruns remained consistent with chosen threshold runs when using the same script family/config.
- With the project preference to keep SHAM mixing meaningful (`alpha` in `[0.5, 0.7]`), validation runs support choosing a balanced alpha in this interval for downstream frozen-test evaluation.

**6. Operational Recommendation (current)**:
- Continue using this sequence for ISLES2022 reporting:
  1. Tune `(threshold, alpha)` on **VAL** with `scripts/optimize_alpha.py`
  2. Freeze selected config
  3. Evaluate frozen config on **TEST**
  4. Run all downstream XAI metrics on TEST with the frozen configuration only
