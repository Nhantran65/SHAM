# Mathematical Formulas 

## 1. Explainability Methods

### 1.1 Grad-CAM
Grad-CAM computes the importance map by using the gradients of the target class score with respect to the feature maps of the final convolutional layer.

**Neuron Importance Weights ($\alpha_k^c$):**
$$ \alpha_k^c = \frac{1}{Z} \sum_{i} \sum_{j} \frac{\partial y^c}{\partial A_{ij}^k} $$

**Grad-CAM Heatmap ($L_{Grad-CAM}^c$):**
$$ L_{Grad-CAM}^c = ReLU \left( \sum_{k} \alpha_k^c A^k \right) $$

*Where:*
- $y^c$: Predicted score for class $c$ (Stroke).
- $A^k$: Feature map $k$ of the last convolutional layer.
- $Z$: Number of pixels in the feature map (Global Average Pooling).
- $ReLU$: Rectified Linear Unit function (ensures only positive contributions are considered).

---

### 1.2 SHAP
We use **GradientExplainer**, which approximates Shapley values by computing the expected gradient of the model output with respect to the input, integrated over a distribution of background samples.

**Shapley Value ($\phi_i$):**
$$ \phi_i = \int_{0}^{1} \frac{\partial f(x' + \alpha(x - x'))}{\partial x_i} d\alpha $$

*Where:*
- $x$: Input image.
- $x'$: Background reference (baseline image).
- $f$: Model function.
- $\phi_i$: Attribution value for pixel $i$.

The SHAP heatmap ($H_{SHAP}$) is derived by averaging the Shapley values across color channels (CT scans are 3-channel duplicates in this case):
$$ H_{SHAP}(i, j) = \frac{1}{C} \sum_{c=1}^{C} \phi_{(i, j, c)} $$

*Note: In the Grad-SHAP implementation, we apply a ReLU operation ($\max(0, x)$) to this heatmap to retain only positive contributions before normalization.*

---

### 1.3 SHAM (Proposed Hybrid Method)
**SHAM (Shapley-Guided Hybrid Activation Mapping)** combines the localization capability of Grad-CAM with the fine-grained details of SHAP using a weighted non-linear combination.

**Formula:**
$$ H_{SHAM} = \left( \alpha \cdot H_{GradCAM}^{norm} + (1 - \alpha) \cdot H_{SHAP}^{norm} \right)^{0.9} $$

*Where:*
- $H^{norm}$: Min-max normalized heatmap (scaled to $[0, 1]$). For SHAP, only positive contributions are used.
- $\alpha$: Optimized weighting factor (determined via IoU maximization).
- $0.9$: Gamma correction factor (non-linear enhancement) to broaden the heatmap coverage for stroke lesions.

---

## 2. Evaluation Metrics

### 2.1 Localization - IoU (Intersection over Union)
Measures the overlap between the generated heatmap (binarized) and the ground truth segmentation mask.

**Formula:**
$$ IoU = \frac{|M_{heatmap} \cap M_{GT}|}{|M_{heatmap} \cup M_{GT}|} $$

*Where:*
- $M_{heatmap}$: Binary mask of the heatmap (thresholded at $T$).
- $M_{GT}$: Ground Truth binary mask provided by radiologists.

---

### 2.2 Pointing Game (Hit Rate)
Evaluates whether the most important pixel falls within the target lesion area.

**Hit Criterion:**
$$ Hit = \begin{cases} 1 & \text{if } p_{max} \in M_{GT} \text{ (within tolerance radius } r) \\ 0 & \text{otherwise} \end{cases} $$

**Hit Rate:**
$$ HitRate = \frac{\# Hits}{\# Total \text{ } Images} $$

*Where:*
- $p_{max}$: Coordinates $(x, y)$ of the pixel with the maximum value in the heatmap.
- $M_{GT}$: Ground Truth mask.

---

### 2.3 Faithfulness Correlation
Measures the correlation between the sum of attribution scores in a subset of pixels and the drop in model probability when those pixels are masked.

**Formula:**
$$ Faithfulness = \text{corr} \left( \sum_{i \in S} H(i), \quad P(y|x) - P(y|x_{masked}) \right) $$

*Where:*
- $S$: Random subset of pixel indices.
- $H(i)$: Heatmap attribution value at pixel $i$.
- $P(y|x)$: Model probability for the predicted class given original input $x$.
- $x_{masked}$: Input image with pixels in $S$ set to baseline.
- $\text{corr}$: Pearson correlation coefficient.

---

### 2.4 Insertion & Deletion AUC

**Deletion (Lower is Better):**
Measures the drop in probability as important pixels are removed.
$$ AUC_{del} = \int_{0}^{1} P(y | x_{remove \le k}) dk $$

**Insertion (Higher is Better):**
Measures the increase in probability as important pixels are added to a baseline image.
$$ AUC_{ins} = \int_{0}^{1} P(y | x_{add \le k}) dk $$

*Where:*
- $k$: Percentage of top pixels ranked by the heatmap importance.

---

### 2.5 Focus Score
Evaluates how well the explanation focuses on the target class patches in a 2x2 mosaic image composed of Target (Stroke) and Non-Target (Normal) images.

**Formula:**
$$ Focus Score = \frac{\sum_{i \in \text{Target}} H(i)}{\sum_{i \in \text{Target}} H(i) + \sum_{j \in \text{Non-Target}} H(j)} $$

*Where:*
- $H(i)$: Sum of heatmap values in the Target patches (e.g., Stroke images).
- $H(j)$: Sum of heatmap values in the Non-Target patches (e.g., Normal images).
- Ideally, Focus Score should be close to **1.0**.

