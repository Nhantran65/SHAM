# Configuration Files

YAML-based configuration system for datasets and models.

## Structure

```
configs/
├── datasets/
│   ├── brain_stroke.yaml    # Brain Stroke CT dataset
│   └── brisc2025.yaml        # BRISC2025 dataset
└── model.yaml                # ConvNeXt_Base model config
```

## Dataset Configuration

**File**: `configs/datasets/{dataset_name}.yaml`

**Required Fields:**
- `name`: Dataset identifier
- `num_classes`: Number of classes (e.g., 3 for Normal/Bleeding/Ischemia)
- `classes`: List of class names
- `data_root`: Path to dataset directory
- `external_test_path`: Path to test set with masks
- `has_masks`: Boolean indicating if masks are available

**Example:**
```yaml
name: brain_stroke
num_classes: 3
classes: [normal, bleeding, ischemia]
data_root: "datasets/brain_stroke"
external_test_path: "datasets/brain_stroke/external_test"
has_masks: true
```

## Model Configuration

**File**: `configs/model.yaml`

**Key Sections:**
- `model_name`: Architecture name (e.g., convnext_base)
- `training`: Training hyperparameters
- `sham`: SHAM-specific parameters
  - `default_alpha`: Default alpha value
  - `gamma_correction`: Gamma factor (default: 0.9)
  - `alpha_optimization`: Alpha search configuration
- `weights`: Paths to model weights

**Example:**
```yaml
model_name: convnext_base
sham:
  default_alpha: 0.7
  gamma_correction: 0.9
weights:
  brain_stroke_best: "weights/convnext_base/brain_stroke_best.pth"
```

## Usage

Load configs in Python:
```python
from src.utils.io_utils import load_config

dataset_config = load_config('configs/datasets/brain_stroke.yaml')
model_config = load_config('configs/model.yaml')
```

Use in CLI:
```bash
python src/pipelines/evaluate_sham.py \\
  --dataset_config configs/datasets/brain_stroke.yaml \\
  --model_config configs/model.yaml
```

## Adding New Dataset Config

1. Copy template:
   ```bash
   cp configs/datasets/brain_stroke.yaml configs/datasets/new_dataset.yaml
   ```

2. Update fields:
   - Change `name` to your dataset name
   - Update paths
   - Modify class names if different

3. Add weights path to `model.yaml`:
   ```yaml
   weights:
     new_dataset_best: "weights/convnext_base/new_dataset_best.pth"
   ```
