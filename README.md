
# Project: Stroke Classification from Brain CT Scans

## 📋 Overview

This project implements a **multi-class to binary stroke classification system** using deep learning on brain CT images. The pipeline processes raw medical imaging data through three main phases:

1. **Phase 1**: Data Preparation & Balancing
2. **Phase 2**: Data Loading & Preprocessing  
3. **Phase 3**: Model Training & Evaluation

The system classifies brain CT scans into three categories during training (Normal, Bleeding, Ischemia) and converts to binary classification (No Stroke / Stroke) for final evaluation.

### Key Features
- ✅ Class imbalance handling via automated augmentation
- ✅ Support for 10 state-of-the-art deep learning architectures
- ✅ Mixed precision training (AMP) for GPU efficiency
- ✅ Comprehensive evaluation metrics (Accuracy, Precision, Recall, F1, AUROC)
- ✅ ROC curves and confusion matrices for binary classification
- ✅ Training history logging and model checkpointing

---

## 📊 Phase 1: Data Preparation & Balancing

### Purpose
The raw dataset is imbalanced: Normal class (62%) vs minority classes (Bleeding 15%, Ischemia 15%). Phase 1 balances the dataset while preserving medical integrity.

### Dataset Structure
```
/dataset/Brain_Stroke_CT_Dataset/
├── Normal/PNG/                 4,427 images
├── Bleeding/PNG/               1,093 images
├── Ischemia/PNG/               1,130 images
└── External_Test/
    ├── PNG/                    200 test images
    └── labels.csv              Binary labels (0: No Stroke, 1: Stroke)
```

### Processing Pipeline

```
Original Data (6,650 images)
    ↓
    ├─ Split 20% → Validation (original, unaugmented)
    │   └─ Val Split: 885 Normal + 223 Bleeding + 226 Ischemia = 1,334 images
    │
    └─ Split 80% → Training (augmented to balance)
        ├─ Copy originals: 3,542 Normal + 873 Bleeding + 904 Ischemia
        └─ Augment minorities to match majority:
            ├─ Normal: 3,542 (no augmentation needed)
            ├─ Bleeding: 3,542 (augmented +2,669 images)
            └─ Ischemia: 3,542 (augmented +2,638 images)
            
Result: 10,626 balanced training images
        1,334 unaugmented validation images
        200 external test images (binary labels)
```

### Augmentation Pipeline

Uses **albumentations** library for medically-safe geometric transformations:

| Transform | Probability | Range | Rationale |
|-----------|-------------|-------|-----------|
| Horizontal Flip | 50% | N/A | Brain CT scans are symmetric |
| Rotation | 75% | ±15° | Realistic patient positioning variation |
| Shift/Scale | 75% | ±10% | Realistic imaging variations |
| Random Scale | 75% | 90%-110% | Zoom/FOV variations |

**Why geometric only?** 
- Preserves medical meaning
- No artifacts that could fool classifiers
- Realistic imaging variations
- Safe for clinical use

### Running Phase 1

```bash
python prepare_dataset.py

# Output:
# processed_data/
# ├── train/
# │   ├── Normal/        (3,542 images)
# │   ├── Bleeding/      (3,542 images)
# │   └── Ischemia/      (3,542 images)
# └── val/
#     ├── Normal/        (885 images)
#     ├── Bleeding/      (223 images)
#     └── Ischemia/      (226 images)
```

### Configuration
Edit `prepare_dataset.py`:
```python
processor = AugmentationProcessor(
    base_path='/path/to/dataset',
    output_path='/path/to/processed_data',
    workers=20,           # Thread workers for augmentation
    val_split=0.2         # 20% validation, 80% training
)
processor.run()
```

---

## 🔄 Phase 2: Data Loading & Preprocessing

### Purpose
Phase 2 loads augmented data from Phase 1 and creates PyTorch DataLoaders with proper transforms and batch creation.

### Data Flow

```
Augmented Images (Phase 1 output)
    ↓
Load as Grayscale
    ├─ Medical CT images are single-channel
    ├─ Read with cv2.IMREAD_GRAYSCALE
    └─ Shape: (512, 512)
    ↓
Convert Grayscale → RGB
    ├─ Duplicate channel: (H, W) → (H, W, 3)
    └─ Preserves information for pretrained models
    ↓
Resize & Normalize
    ├─ Resize to 224×224 (ImageNet standard)
    ├─ Apply ImageNet normalization:
    │   └─ mean=[0.485, 0.456, 0.406]
    │   └─ std=[0.229, 0.224, 0.225]
    └─ Convert to tensor [0, 1] range
    ↓
Create Batches
    ├─ Training: shuffle=True, batch_size=32
    ├─ Validation: shuffle=False, batch_size=32
    └─ Test: shuffle=False, batch_size=32
```

### Dataset Class: `StrokeCTDataset`

```python
class StrokeCTDataset(torch.utils.data.Dataset):
    """Load Brain Stroke CT images with grayscale→RGB conversion"""
    
    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform
    
    def __getitem__(self, idx):
        # Load as grayscale
        image = cv2.imread(self.image_paths[idx], cv2.IMREAD_GRAYSCALE)
        
        # Convert to RGB
        image_rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        
        # Apply transforms
        if self.transform:
            image_rgb = self.transform(image_rgb)
        
        return image_rgb, self.labels[idx]
```

### Using Phase 2

```python
from data_loader import get_dataloaders

# Get dataloaders (automatic train/val/test splits)
train_loader, val_loader, test_loader = get_dataloaders(
    processed_data_path='./processed_data',
    external_test_path='./dataset/Brain_Stroke_CT_Dataset/External_Test',
    batch_size=32,
    image_size=224,
    num_workers=4
)

# Use in training
for batch_images, batch_labels in train_loader:
    # batch_images: (32, 3, 224, 224) - normalized RGB tensors
    # batch_labels: (32,) - labels [0, 1, 2]
    model_output = model(batch_images.to(device))
    loss = criterion(model_output, batch_labels.to(device))
```

### DataLoader Specifications

| Split | Count | Batches | Labels | Shuffle |
|-------|-------|---------|--------|---------|
| Train | 10,626 | 332 | 3-class (0, 1, 2) | Yes |
| Val | 1,334 | 42 | 3-class (0, 1, 2) | No |
| Test | 200 | 7 | 2-class (0, 1) | No |

**Label Mapping**:
- Training/Validation (3-class):
  - 0 = Normal
  - 1 = Bleeding  
  - 2 = Ischemia
- Test (2-class):
  - 0 = No Stroke (Normal)
  - 1 = Stroke (Bleeding + Ischemia combined)

### Image Transform Pipeline

```python
transforms.Compose([
    transforms.ToPILImage(),           # numpy → PIL
    transforms.Resize((224, 224)),     # input size
    transforms.ToTensor(),             # PIL → torch [0, 1]
    transforms.Normalize(              # ImageNet normalization
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])
```

---

## 🧠 Phase 3: Model Training & Evaluation

### Supported Architectures

Phase 3 supports **10 state-of-the-art models** from `timm` library:

| Model | Architecture | Parameters | 
|-------|--------------|------------|
| `convnext_base` ⭐ | ConvNeXt | 88.6M | 
| `resnet101` | ResNet | 44.5M | |
| `densenet201` | DenseNet | 20.0M | 
| `inception_v3` | Inception | 27.2M | 
| `tf_efficientnetv2_m.in21k_ft_in1k` | EfficientNetV2 | 54.1M | 
| `regnetx_160` | RegNet | 54.3M | 
| `vit_base_patch16_224` | Vision Transformer | 86.6M |
| `swin_base_patch4_window7_224` | Swin Transformer | 87.8M | 
| `maxvit_tiny_tf_224` | MaxViT | 29.1M | 
| `volo_d1_224` | VOLO | 86.6M |

### Training Pipeline

#### 1. Initialize Trainer
```python
from train import StrokeTrainer

trainer = StrokeTrainer(
    model_name='convnext_base',
    epochs=50,
    batch_size=32,
    lr=1e-4,
    device='cuda'
)
```

#### 2. Load Data
```python
from data_loader import get_dataloaders

train_loader, val_loader, _ = get_dataloaders(
    processed_data_path='./processed_data',
    external_test_path='./dataset/Brain_Stroke_CT_Dataset/External_Test',
    batch_size=32,
    num_workers=4
)
```

#### 3. Train Model
```bash
python train.py \
    --model_name convnext_base \
    --epochs 50 \
    --batch_size 32 \
    --lr 1e-4 \
    --device cuda \
    --num_workers 4
```

### Training Configuration

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--model_name` | required | Model architecture name |
| `--epochs` | 50 | Training epochs |
| `--batch_size` | 32 | Batch size |
| `--lr` | 1e-4 | Learning rate |
| `--device` | cuda | CPU or CUDA device |
| `--num_workers` | 4 | Data loader workers |

### Training Strategy

**Optimizer**: AdamW
- Learning rate: 1e-4
- Weight decay: 1e-5 (L2 regularization)

**Learning Rate Scheduler**: CosineAnnealingLR
- T_max: number of epochs
- Eta_min: 1e-6 (minimum LR)

**Loss Function**: CrossEntropyLoss (3-class)

**Mixed Precision**: Automatic Mixed Precision (AMP)
- Reduces memory usage
- Speeds up training
- Maintains accuracy

**Gradient Clipping**: max_norm=1.0
- Prevents exploding gradients
- Improves stability

### Training Metrics (Per Epoch)

Model training logs the following metrics each epoch:

```
Epoch [1/50] | Train Loss: 0.8234 | Val Loss: 0.7123 | F1: 0.7856 | Acc: 0.7934 | AUROC: 0.8523 | LR: 1.00e-04
Epoch [2/50] | Train Loss: 0.5623 | Val Loss: 0.5234 | F1: 0.8456 | Acc: 0.8523 | AUROC: 0.9123 | LR: 9.99e-05
```

**Metrics Explained**:
- **Train Loss**: 3-class classification loss on training set
- **Val Loss**: 3-class classification loss on validation set
- **F1**: Macro-averaged F1 score across 3 classes
- **Accuracy**: Fraction of correct predictions
- **AUROC**: Area Under ROC Curve (macro-averaged)
- **LR**: Current learning rate

### Checkpointing Strategy

Model saves automatically when validation **F1 score improves**:

```
✓ Best model saved: ./weights/convnext_base_best.pth (F1: 0.8923)
```

Files saved:
- `./weights/{model_name}_best.pth` - Best model weights
- `./logs/{model_name}_history.json` - Training history

### Training Example Output

```
================================================================================
Training convnext_base for 50 epochs
================================================================================

Epoch [1/50] | Train Loss: 0.8234 | Val Loss: 0.7123 | F1: 0.7856 | Acc: 0.7934 | AUROC: 0.8523 | LR: 1.00e-04
  ✓ Best model saved: ./weights/convnext_base_best.pth (F1: 0.7856)
  
Epoch [2/50] | Train Loss: 0.5623 | Val Loss: 0.5234 | F1: 0.8456 | Acc: 0.8523 | AUROC: 0.9123 | LR: 9.99e-05
  ✓ Best model saved: ./weights/convnext_base_best.pth (F1: 0.8456)

... (48 more epochs) ...

================================================================================
Training Complete!
Best F1-Score: 0.9123 at Epoch 28
Best weights saved: ./weights/convnext_base_best.pth
================================================================================

Training history saved: ./logs/convnext_base_history.json
```

### Evaluation Pipeline

#### 1. Load Model & Weights
```python
from evaluate import StrokeEvaluator

evaluator = StrokeEvaluator(
    model_name='convnext_base',
    weights_path='./weights/convnext_base_best.pth',
    device='cuda'
)
```

#### 2. Load Test Data
```python
from data_loader import get_dataloaders

_, _, test_loader = get_dataloaders(
    processed_data_path='./processed_data',
    external_test_path='./dataset/Brain_Stroke_CT_Dataset/External_Test',
    batch_size=32,
    num_workers=4
)
```

#### 3. Evaluate Model
```bash
python evaluate.py \
    --model_name convnext_base \
    --weights_path ./weights/convnext_base_best.pth \
    --device cuda \
    --save_results
```

### Binary Classification Logic

Training uses 3 classes, but test set requires binary classification:

```
3-Class Model Output: [P(Normal), P(Bleeding), P(Ischemia)]

Binary Conversion:
    P(Stroke) = P(Bleeding) + P(Ischemia)
    
    IF P(Stroke) > P(Normal):
        Prediction = 1 (Stroke)
    ELSE:
        Prediction = 0 (No Stroke)
```

### Evaluation Metrics

For binary test set (No Stroke vs Stroke):

| Metric | Formula | Interpretation |
|--------|---------|-----------------|
| **Accuracy** | (TP + TN) / (TP+TN+FP+FN) | Overall correctness |
| **Precision** | TP / (TP + FP) | Of predicted strokes, how many are correct? |
| **Recall** | TP / (TP + FN) | Of actual strokes, how many are found? |
| **F1-Score** | 2 × (P × R) / (P + R) | Balanced P-R tradeoff |
| **AUROC** | Area under ROC curve | Performance at all thresholds |

### Evaluation Output Example

```
================================================================================
Evaluating convnext_base on Binary Test Set
================================================================================

Evaluated 1/7 batches
Evaluated 2/7 batches
...
Evaluated 7/7 batches

Binary Classification Report:
              precision    recall  f1-score   support

      No Stroke       0.89      0.92      0.90       131
          Stroke       0.91      0.87      0.89        69

    accuracy                           0.90       200
   macro avg       0.90      0.90      0.90       200
weighted avg       0.90      0.90      0.90       200

Binary Metrics:
  Accuracy: 0.9050
  Precision: 0.9130
  Recall: 0.8696
  F1-Score: 0.8909
  AUROC: 0.9234

Confusion Matrix:
[[120  11]
 [ 9  60]]

[SAVED] Metrics: ./evaluation_results/convnext_base_metrics.txt
[SAVED] ROC Curve: ./evaluation_results/convnext_base_roc_curve.png
[SAVED] Confusion Matrix: ./evaluation_results/convnext_base_confusion_matrix.png
```

### Output Files

Evaluation produces three files in `./evaluation_results/`:

1. **`{model_name}_metrics.txt`** - Evaluation summary
   ```
   Evaluation Results for convnext_base
   ==================================================
   
   Accuracy: 0.9050
   Precision: 0.9130
   Recall: 0.8696
   F1-Score: 0.8909
   AUROC: 0.9234
   
   Confusion Matrix:
   [[120  11]
    [ 9  60]]
   ```

2. **`{model_name}_roc_curve.png`** - ROC curve plot

3. **`{model_name}_confusion_matrix.png`** - Confusion matrix heatmap

---

## 📁 Project Structure

```
/root/{project_dir}/
│
├── 📄 README.md (this file)
├── 📋 requirements.txt
├── 📦 pyproject.toml
│
├── 🔄 Phase 1: Data Preparation
│   └── prepare_dataset.py          # Augmentation processor
│
├── 🔄 Phase 2: Data Loading  
│   └── data_loader.py              # DataLoaders + transforms
│
├── 🧠 Phase 3: Training & Evaluation
│   ├── train.py                    # Model trainer
│   ├── evaluate.py                 # Model evaluator
│   └── main.py                     # Entry point
│
├── 📊 Input Data
│   └── dataset/
│       └── Brain_Stroke_CT_Dataset/
│           ├── Normal/PNG/
│           ├── Bleeding/PNG/
│           ├── Ischemia/PNG/
│           └── External_Test/
│
├── 💾 Processed Data (Phase 1 output)
│   └── processed_data/
│       ├── train/
│       │   ├── Normal/
│       │   ├── Bleeding/
│       │   └── Ischemia/
│       └── val/
│           ├── Normal/
│           ├── Bleeding/
│           └── Ischemia/
│
├── 🎯 Model Weights (Phase 3 output)
│   └── weights/
│       ├── convnext_base_best.pth
│       ├── resnet101_best.pth
│       └── ...
│
├── 📈 Training Logs (Phase 3 output)
│   └── logs/
│       ├── convnext_base_history.json
│       ├── resnet101_history.json
│       └── ...
│
└── 📊 Evaluation Results (Phase 3 output)
    └── evaluation_results/
        ├── convnext_base_metrics.txt
        ├── convnext_base_roc_curve.png
        ├── convnext_base_confusion_matrix.png
        └── ...
```

---