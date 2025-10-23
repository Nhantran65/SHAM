
# Project Architecture: Explainable AI for Stroke Classification

## System Overview

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                          STROKE CLASSIFICATION PROJECT                      │
│                      Explainable AI for Medical Imaging                     │
└─────────────────────────────────────────────────────────────────────────────┘

                              INPUT: Raw Dataset
                                      │
                                      ▼
                      ┌──────────────────────────────┐
                      │   PHASE 1: DATA PREPARATION  │
                      │   (prepare_dataset.py)       │
                      └──────────────────────────────┘
                                      │
                ┌───────────────────────────────────────────────┐
                │                                               │
                ▼                                               ▼
        ┌──────────────────┐                      ┌──────────────────────┐
        │   Normal Class   │                      │  Minority Classes    │
        │  (4,427 images)  │                      │  (Bleeding/Ischemia) │
        │   No Augment     │                      │   With Augmentation  │
        └──────────────────┘                      └──────────────────────┘
                │                                               │
                └───────────────────────────────────────────────┘
                                      │
                                      ▼
                    ┌────────────────────────────────┐
                    │   Balanced Dataset             │
                    │   • Normal: 4,427 images       │
                    │   • Bleeding: 4,427 images     │
                    │   • Ischemia: 4,427 images     │
                    │   Total: 13,281 images         │
                    └────────────────────────────────┘
                                      │
                                      ▼
                      ┌──────────────────────────────┐
                      │   PHASE 2: DATA LOADING      │
                      │   (data_loader.py)           │
                      └──────────────────────────────┘
                                      │
                ┌───────────────────────────────────────────────┐
                │                                               │
                ▼                                               ▼
        ┌──────────────────────────┐            ┌──────────────────────┐
        │ Training Split (90%)     │            │ External Test        │
        │ • 11,952 train images    │            │ • 200 test images    │
        │ • 1,329 val images       │            │ • Binary labels      │
        │ • 3-class labels         │            │ • 0: No Stroke       │
        └──────────────────────────┘            │ • 1: Stroke          │
                                                └──────────────────────┘
                                                        │
                ┌───────────────────────────────────────┘
                ▼
        ┌──────────────────────────┐
        │   PyTorch DataLoaders    │
        │ • train_loader (373      │
        │   batches @32)           │
        │ • val_loader (42 batches)│
        │ • test_loader (7 batches)│
        └──────────────────────────┘
                │
                ▼
        ┌──────────────────────────┐
        │ Images Ready for Models  │
        │ • Shape: (B, 3, 224, 224)│
        │ • Type: RGB uint8        │
        │ • Normalized             │
        │ • Labels: [0, 1, 2]      │
        └──────────────────────────┘
                │
                ├─────────────────────────────────────────────┐
                │                                             │
                ▼                                             ▼
        ┌──────────────────────┐            ┌──────────────────────────┐
        │  PHASE 3: TRAINING   │            │  PHASE 4: EXPLAINABILITY │
        │  (In Development)    │            │  (In Development)        │
        │                      │            │                          │
        │ • ResNet50           │            │ • Grad-SHAP              │
        │ • DenseNet121        │            │ • Grad-CAM               │
        │ • EfficientNet       │            │ • SHAP Analysis          │
        │ • Hyperparameter     │            │ • Visualization          │
        │   tuning             │            │ • Comparison Metrics     │
        └──────────────────────┘            └──────────────────────────┘
```

## Component Details

### Phase 1: Data Preparation (prepare_dataset.py)

```
AugmentationProcessor
├── __init__(base_path, output_path)
│   └── Initialize paths and augmentation pipeline
│
├── _define_augmentations()
│   └── Create albumentations Compose pipeline:
│       ├── HorizontalFlip (p=0.5)
│       ├── Rotate (±15°, p=0.75)
│       ├── ShiftScaleRotate (p=0.75)
│       └── RandomScale (90%-110%, p=0.75)
│
├── run()
│   ├── Count images per class
│   ├── Identify majority class
│   ├── Create output directories
│   ├── Process Normal (copy only)
│   ├── Process Bleeding (copy + augment)
│   ├── Process Ischemia (copy + augment)
│   └── Print summary report
│
├── _count_images()
│   └── Return {class_name: count} dict
│
├── _create_output_structure()
│   └── Create processed_data/train/{class}/
│
├── _process_normal_class()
│   └── shutil.copy2() all Normal images
│
└── _process_minority_class(class_name, target_count)
    └── Loop:
        ├── Copy originals
        ├── Randomly select image
        ├── Apply augmentation
        ├── Save as aug_XXXXXX.png
        └── Until count == target_count
```

### Phase 2: Data Loading (data_loader.py)

```
StrokeCTDataset(torch.utils.data.Dataset)
├── __init__(image_paths, labels, transform)
│   └── Store paths, labels, transforms
│
├── __len__()
│   └── Return len(image_paths)
│
└── __getitem__(idx)
    ├── Load image as grayscale: cv2.imread(..., IMREAD_GRAYSCALE)
    ├── Convert to RGB: cv2.cvtColor(..., COLOR_GRAY2BGR)
    ├── Apply transform (if provided)
    ├── Normalize: .float() / 255.0
    └── Return (tensor[3, H, W], label)


get_dataloaders(processed_data_path, external_test_path, ...)
├── Define val_test_transform:
│   ├── ToPILImage()
│   ├── Resize(224, 224)
│   ├── ToTensor()
│   └── Normalize(ImageNet stats)
│
├── Load training data:
│   ├── Scan processed_data/train/{class}/*.png
│   ├── Create (image_path, label) pairs
│   └── Labels: 0=Normal, 1=Bleeding, 2=Ischemia
│
├── Split train/val (90/10):
│   └── train_test_split(stratify=labels)
│
├── Load test data:
│   ├── Read External_Test/labels.csv
│   ├── Create (image_path, binary_label) pairs
│   └── Labels: 0=No Stroke, 1=Stroke
│
├── Create datasets:
│   ├── train_dataset = StrokeCTDataset(...)
│   ├── val_dataset = StrokeCTDataset(...)
│   └── test_dataset = StrokeCTDataset(...)
│
├── Create dataloaders:
│   ├── train_loader: shuffle=True, num_workers=4
│   ├── val_loader: shuffle=False, num_workers=4
│   └── test_loader: shuffle=False, num_workers=4
│
└── Return (train_loader, val_loader, test_loader)
```

## Data Flow

### Step 1: Original Dataset
```
/dataset/Brain_Stroke_CT_Dataset/
├── Normal/PNG/               (4,427 images)
├── Bleeding/PNG/             (1,093 images)
├── Ischemia/PNG/             (1,130 images)
└── External_Test/
    ├── PNG/                  (200 images)
    └── labels.csv            (binary labels)
```

### Step 2: Augmentation Pipeline
```
For each image:
  1. Load as grayscale (H, W)
  2. Apply random augmentation:
     ├── 50% chance: Horizontal flip
     ├── 75% chance: Rotate ±15°
     ├── 75% chance: Shift/Scale/Rotate
     └── 75% chance: Scale 90%-110%
  3. Save with unique name (aug_XXXXXX.png)
  4. Repeat until target count reached
```

### Step 3: Grayscale to RGB Conversion
```
Grayscale Image              RGB Image              Tensor
┌────────────────┐          ┌────────────────┐     ┌──────────┐
│ (512, 512)     │   ──→    │ (512, 512, 3)  │ ──→ │ (3, 224, │
│ Single Channel │   Dup    │ 3 Channels     │ Res │ 224)     │
│ Pixel Values   │   Gray   │ Same Values    │ ize │ Float32  │
│ 0-255          │          │ 0-255          │ Norm│ 0-1      │
└────────────────┘          └────────────────┘     └──────────┘
```

### Step 4: Batch Processing
```
DataLoader returns batches:
  Shape: (batch_size, channels, height, width)
  Shape: (32, 3, 224, 224)
  
  Batch[0]:  RGB image 1
  Batch[1]:  RGB image 2
  ...
  Batch[31]: RGB image 32
  
  Labels: [0, 1, 2, 0, 1, ...]
```

## Class Distribution

### Original Dataset
```
Normal:    4,427 (62.3%)  ████████████████████████████░
Ischemia:  1,130 (15.9%)  ██████░
Bleeding:  1,093 (15.4%)  █████░
```

### Balanced Dataset
```
Normal:    4,427 (33.3%)  ████████████
Ischemia:  4,427 (33.3%)  ████████████
Bleeding:  4,427 (33.3%)  ████████████
Augmented:    6,631 synthetic images (+100% for minorities)
```

### Test Dataset
```
No Stroke: 131 (65.5%)  ███████████████████████░
Stroke:     69 (34.5%)  ███████████░
```

## Data Split Strategy

```
Total Balanced Data (13,281 images)
       │
       ├─── Train Split: 11,952 images (90%)
       │    └─ Stratified by class
       │       ├─ Normal: 3,985 (33.3%)
       │       ├─ Bleeding: 3,984 (33.3%)
       │       └─ Ischemia: 3,983 (33.3%)
       │
       └─── Validation Split: 1,329 images (10%)
            └─ Stratified by class
               ├─ Normal: 442 (33.3%)
               ├─ Bleeding: 443 (33.3%)
               └─ Ischemia: 444 (33.3%)

External Test Set: 200 images (binary)
└─ No Stroke: 131 (65.5%)
└─ Stroke: 69 (34.5%)
```

## Key Design Decisions

### 1. Why Geometric Augmentations?
- ✅ Preserve medical meaning (no problematic artifacts)
- ✅ Realistic CT scan variations
- ✅ Symmetric CT images support horizontal flip
- ✅ Minor rotations/translations realistic for imaging

### 2. Why Copy Originals Before Augmentation?
- ✅ Original data always present (no loss)
- ✅ Augmented versions are additional diversity
- ✅ Better generalization

### 3. Why Grayscale to RGB?
- ✅ Pretrained ImageNet models expect 3 channels
- ✅ Duplicating channel preserves information
- ✅ No loss compared to single-channel models
- ✅ Access to transfer learning benefits

### 4. Why ImageNet Normalization?
- ✅ Trained on ImageNet (mean, std defined)
- ✅ Accelerates convergence
- ✅ Standard practice for transfer learning

### 5. Why Stratified Split?
- ✅ Maintains class distribution in train/val
- ✅ Prevents class imbalance in splits
- ✅ More reliable cross-dataset validation

## Future Extensions

### Phase 3: Model Training
```
┌─────────────────────────────────────────┐
│   Supported Architectures               │
├─────────────────────────────────────────┤
│ • ResNet50 (torchvision.models)         │
│ • DenseNet121 (Efficient gradient flow) │
│ • EfficientNetB0-B2 (SOTA efficiency)   │
│ • Vision Transformers (Attention-based) │
└─────────────────────────────────────────┘

Training Loop:
  for epoch in range(100):
    for batch, (images, labels) in enumerate(train_loader):
      logits = model(images)  # (32, 3) for 3-class
      loss = criterion(logits, labels)
      optimizer.zero_grad()
      loss.backward()
      optimizer.step()
```

### Phase 4: Explainability
```
┌─────────────────────────────────────────┐
│   Explainability Methods                │
├─────────────────────────────────────────┤
│ • Grad-SHAP (Novel - Primary)           │
│ • Grad-CAM (Class activation maps)      │
│ • SHAP (Shapley additive explanations)  │
└─────────────────────────────────────────┘

Visualization:
  For each prediction:
    1. Generate saliency map
    2. Overlay on original image
    3. Highlight important regions
    4. Quantify explanation quality
```

---

**Architecture Version**: 1.0  
**Last Updated**: October 22, 2025  
**Status**: Phase 1 & 2 Complete ✅
