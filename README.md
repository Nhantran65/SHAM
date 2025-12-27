## 1. Dataset & Preprocessing
* **Data Source:** [Brain Stroke CT Dataset (Kaggle)](https://www.kaggle.com/datasets/ozguraslank/brain-stroke-ct-dataset/data)

* **Data Statistics (Original Dataset):** A total of **6,650** CT scan images, including:

* **Normal:** 4,427 images.

* **Bleeding (Brain Hemorrhage):** 1,093 images.

* **Ischemia (Ischemic Ischemia):** 1,130 images.

* **Test Set:** Using **200** separate images (with Ground Truth Mask and Overlay) to independently evaluate the XAI model and method.

* **Data Split:**

* **Ratio:** 80% Training / 20% Validation.

* **Augmentation Pipeline:** Use Albumentations with techniques such as HorizontalFlip, Rotate (±15°), ShiftScaleRotate, and RandomScale to correct the imbalance between the Normal and Stroke layers.

## 2. Deep Learning Models & Evaluation
Tested 10 models, divided into 2 groups:
* **CNNs:** `ResNet101`, `DenseNet201`, `Inception_v3`, `EfficientNetV2_M`, `ConvNeXt_Base`, `RegNetX_160`.

* **Transformers/Hybrids:** `ViT_Base_Patch16`, `Swin_Base_Patch4`, `MaxViT_Tiny`, `VOLO_D1`.

**Assessment Method:**

* The model uses a 3-layer output (Normal, Bleeding, Ischemia), but when evaluating diagnostic performance, the problem is reduced to **Binary Classification (Normal vs. Stroke)**.

* **Stroke Probability** = $P(Bleeding) + P(Ischemia)$.

* **Metrics:** Accuracy, Precision, Recall, F1-Score, AUROC.

**Best Model: ConvNeXt**
* **Accuracy:** 0.9650
* **Precision:** 0.9846
* **Recall:** 0.9143
* **F1-Score:** 0.9481
* **AUROC:** 0.9855

## 3. Training Pipeline
* ​​**Loss Function:** `CrossEntropyLoss`.

* **Optimizer:** `AdamW` (Weight Decay to avoid overfitting).

* **Scheduler:** `CosineAnnealingLR`.

* Use `GradScaler` (Automatic Mixed Precision) to optimize speed and memory.

## 4. Explainable AI (XAI) - Grad-SHAP
**Calculation Formula:**
$$H_{GradSHAP} = \left( \alpha \cdot H_{GradCAM}^{norm} + (1 - \alpha) \cdot H_{SHAP}^{norm} \right)^{0.9}$$

*Where:*

* $H^{norm}$: Heatmap normalized to [0, 1]. For SHAP, only positive contributions are retained.

* **$\alpha$ (Alpha):** Optimization weight to balance Grad-CAM and SHAP. The $\alpha$ value is found in the range [0, 1] to maximize coverage (IoU).

* **Exponent 0.9 (Gamma Correction):** Is a non-linear enhancement factor.

* *Why use 0.9?* Brain lesions are often widespread and have blurred edges. The exponent $0.9$ helps "pull" heatmap values ​​at the edges higher, expanding the heatmap coverage to better match the actual lesion, avoiding the heatmap focusing on a single peak point.

## 5. Explainability Metrics (XAI Metrics)
A quantitative system for evaluating the quality of explanatory heatmaps is based on 5 metrics:

1. **Localization - IoU (Intersection over Union):**

* Measures the degree of agreement between the (binaryized) heatmap region and the Ground Truth Mask of the test set.

* *Comparison:* Directly compare the IoU performance of **Grad-SHAP** with the two component methods, **Grad-CAM** and **SHAP**, individually to demonstrate improvement.

2. **Pointing Game (Hit Rate):**

* Check if the most important pixel (Max activation) is within the affected area.

* Sensitivity Analysis:* Perform evaluations with different tolerance radii (**1, 5, 10, 20 pixels**) for each method (Grad-CAM, SHAP, Grad-SHAP) to assess the sensitivity and stability of the localization.

3. **Faithfulness Correlation:**

* Measure the correlation between the pixel attribution score and the change in the model's predicted probability when masking that pixel.

4. **Insertion & Deletion AUC:**

* **Insertion AUC:** The area under the curve when gradually adding important pixels to the background image (higher is better).

* **Deletion AUC:** The area under the curve when gradually removing important pixels from the original image (lower is better).

5. **Focus Score:**

* Uses a mosaic (2x2) image stitching technique consisting of stroke and normal images.

* Measures the ratio of heatmap energy focused on disease-containing cells (Stroke patches) compared to background cells (Normal patches).