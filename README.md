## 1. Dataset & Preprocessing
*   **Nguồn dữ liệu:** [Brain Stroke CT Dataset (Kaggle)](https://www.kaggle.com/datasets/ozguraslank/brain-stroke-ct-dataset/data)
*   **Thống kê dữ liệu (Original Dataset):** Tổng cộng **6,650** ảnh CT scan, bao gồm:
    *   **Normal (Bình thường):** 4,427 ảnh.
    *   **Bleeding (Xuất huyết não):** 1,093 ảnh.
    *   **Ischemia (Thiếu máu cục bộ):** 1,130 ảnh.
*   **Tập Test:** Sử dụng **200** ảnh riêng biệt (có kèm Ground Truth Mask và Overlay) để đánh giá độc lập mô hình và phương pháp XAI.
*   **Chia dữ liệu (Data Split):**
    *   **Tỷ lệ:** 80% Training / 20% Validation.
    *   **Augmentation Pipeline:** Sử dụng `Albumentations` với các kỹ thuật: HorizontalFlip, Rotate (±15°), ShiftScaleRotate và RandomScale để khắc phục sự mất cân bằng giữa lớp Normal và lớp Stroke.

## 2. Deep Learning Models & Evaluation
Thử nghiệm trên 10 mô hình, chia làm 2 nhóm:
*   **CNNs:** `ResNet101`, `DenseNet201`, `Inception_v3`, `EfficientNetV2_M`, `ConvNeXt_Base`, `RegNetX_160`.
*   **Transformers/Hybrids:** `ViT_Base_Patch16`, `Swin_Base_Patch4`, `MaxViT_Tiny`, `VOLO_D1`.

**Phương pháp đánh giá:**
*   Mô hình output 3 lớp (Normal, Bleeding, Ischemia), nhưng khi đánh giá hiệu năng chẩn đoán bệnh, bài toán được quy về **Binary Classification (Normal vs. Stroke)**.
*   **Stroke Probability** = $P(Bleeding) + P(Ischemia)$.
*   **Metrics:** Accuracy, Precision, Recall, F1-Score, AUROC.

**Kết quả tốt nhất (Best Model): ConvNeXt**
*   **Accuracy:** 0.9650
*   **Precision:** 0.9846
*   **Recall:** 0.9143
*   **F1-Score:** 0.9481
*   **AUROC:** 0.9855

## 3. Quá trình Huấn luyện (Training Pipeline)
*   **Loss Function:** `CrossEntropyLoss`.
*   **Optimizer:** `AdamW` (Weight Decay để tránh overfitting).
*   **Scheduler:** `CosineAnnealingLR`.
*   Sử dụng `GradScaler` (Automatic Mixed Precision) để tối ưu hóa tốc độ và bộ nhớ.

## 4. Explainable AI (XAI) - Grad-SHAP
**Công thức tính toán:**
$$H_{GradSHAP} = \left( \alpha \cdot H_{GradCAM}^{norm} + (1 - \alpha) \cdot H_{SHAP}^{norm} \right)^{0.9}$$

*Trong đó:*
*   $H^{norm}$: Heatmap đã được chuẩn hóa về [0, 1]. Với SHAP, chỉ giữ lại các giá trị dương (positive contributions).
*   **$\alpha$ (Alpha):** Trọng số tối ưu hóa giúp cân bằng giữa Grad-CAM và SHAP. Giá trị $\alpha$ được tìm trong khoảng [0, 1] để tối đa hóa độ bao phủ (IoU).
*   **Mũ 0.9 (Gamma Correction):** Là hệ số tinh chỉnh phi tuyến (Non-linear enhancement).
    *   *Tại sao dùng 0.9?* Vùng tổn thương não thường lan rộng và có biên mờ. Phép mũ $0.9$ giúp "kéo" các giá trị heatmap ở vùng biên lên cao hơn, mở rộng vùng bao phủ của heatmap để khớp tốt hơn với tổn thương thực tế, tránh việc heatmap chỉ tập trung vào một điểm cực đại duy nhất.

## 5. Metrics đánh giá độ Explainability (XAI Metrics)
Hệ thống đánh giá định lượng chất lượng của bản đồ giải thích (heatmap) dựa trên 5 metrics:

1.  **Localization - IoU (Intersection over Union):**
    *   Đo độ trùng khớp giữa vùng heatmap (đã nhị phân hóa) và Ground Truth Mask của tập Test.
    *   *So sánh:* Thực hiện so sánh trực tiếp hiệu suất IoU của **Grad-SHAP** so với hai phương pháp thành phần là **Grad-CAM** và **SHAP** riêng lẻ để chứng minh sự cải thiện.

2.  **Pointing Game (Hit Rate):**
    *   Kiểm tra xem pixel quan trọng nhất (Max activation) có nằm trong vùng tổn thương hay không.
    *   *Sensitivity Analysis:* Thực hiện đánh giá với nhiều bán kính dung sai khác nhau (**1, 5, 10, 20 pixels**) cho từng phương pháp (Grad-CAM, SHAP, Grad-SHAP) để đánh giá độ nhạy và độ ổn định của việc định vị.

3.  **Faithfulness Correlation:**
    *   Đo lường sự tương quan giữa điểm số attribution của pixel và sự thay đổi xác suất dự đoán của mô hình khi che (mask) pixel đó.

4.  **Insertion & Deletion AUC:**
    *   **Insertion AUC:** Diện tích dưới đường cong khi thêm dần pixel quan trọng vào ảnh nền (Càng cao càng tốt).
    *   **Deletion AUC:** Diện tích dưới đường cong khi xóa dần pixel quan trọng khỏi ảnh gốc (Càng thấp càng tốt).

5.  **Focus Score:**
    *   Sử dụng kỹ thuật ghép ảnh Mosaic (2x2) gồm ảnh Stroke và Normal.
    *   Đo lường tỷ lệ năng lượng heatmap tập trung vào các ô chứa bệnh (Stroke patches) so với các ô nền (Normal patches).
