# SHAM Project - Scripts

Collection of automation scripts for dataset management and cross-dataset analysis.

## Available Scripts

### `download_brisc2025.sh`
Download BRISC2025 dataset from Kaggle.

**Usage:**
```bash
bash scripts/download_brisc2025.sh
```

**Requirements:**
- Kaggle API credentials configured (`~/.kaggle/kaggle.json`)
- `kaggle` command-line tool installed

### `run_full_pipeline.sh`
Run complete SHAM pipeline for a dataset (prepare → train → optimize → evaluate).

**Usage:**
```bash
bash scripts/run_full_pipeline.sh brain_stroke
bash scripts/run_full_pipeline.sh brisc2025
```

### `evaluate_all_datasets.sh`
Batch evaluation across all datasets.

**Usage:**
```bash
bash scripts/evaluate_all_datasets.sh
```

### `generate_comparison_report.py`
Generate cross-dataset comparison report and visualizations.

**Usage:**
```bash
python scripts/generate_comparison_report.py
```

---

## Quick Start Examples

```bash
# Download new dataset
bash scripts/download_brisc2025.sh

# Run full pipeline on Brain Stroke
bash scripts/run_full_pipeline.sh brain_stroke

# Evaluate all datasets and generate report
bash scripts/evaluate_all_datasets.sh
python scripts/generate_comparison_report.py
```
