# BRISC2025 Fidelity/Faithfulness: So sánh Version Cũ vs Mới

**Version cũ** (protocol có vấn đề):
- `results/brisc2025/fidelity_faithfulness/`
- SHAP background: lấy từ chính ảnh đang evaluate (data leakage)
- Skip mẫu: pred_prob < 0.6, hoặc pred_class ≠ eval_class

**Version mới** (protocol chuẩn):
- `debug/brisc2025/fidelity_seed_42/`
- SHAP background: lấy từ train split
- Không skip: giữ tất cả mẫu đã sample, explain theo model prediction

---

## Bảng 1: SHAM với γ=0.9 (gamma)

| Class / Metric | Version cũ (Grad-CAM) | Version mới (Grad-CAM) | Δ | Version cũ (SHAM) | Version mới (SHAM) | Δ | Version cũ (SHAP) | Version mới (SHAP) | Δ |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **GLIOMA** ||||||||||
| Score Fidelity | 0.846 | 0.844 | -0.002 | 0.854 | 0.853 | -0.001 | **0.999** | 0.990 | **-0.009** |
| Decision Fidelity | 0.859 | 0.861 | +0.002 | 0.865 | 0.869 | +0.004 | **1.000** | 0.997 | -0.003 |
| Faithfulness | 0.366 | 0.357 | -0.009 | 0.372 | 0.373 | +0.001 | 0.392 | 0.382 | -0.010 |
| **MENINGIOMA** ||||||||||
| Score Fidelity | **0.999** | 0.998 | -0.001 | **0.999** | 0.998 | -0.001 | **1.000** | **1.000** | 0 |
| Decision Fidelity | **0.999** | 0.998 | -0.001 | **0.999** | 0.999 | 0 | **1.000** | **1.000** | 0 |
| Faithfulness | 0.718 | 0.722 | +0.004 | **0.728** | **0.729** | +0.001 | 0.663 | 0.682 | +0.019 |
| **PITUITARY** ||||||||||
| Score Fidelity | 0.604 | 0.601 | -0.003 | 0.604 | 0.618 | +0.014 | **0.950** | 0.958 | +0.008 |
| Decision Fidelity | 0.619 | 0.610 | -0.009 | 0.614 | 0.629 | +0.015 | **0.955** | 0.959 | +0.004 |
| Faithfulness | **0.903** | 0.891 | -0.012 | **0.904** | 0.890 | -0.014 | **0.907** | 0.902 | -0.005 |
| **NO_TUMOR** ||||||||||
| Score Fidelity | 0.962 | 0.958 | -0.004 | 0.965 | 0.963 | -0.002 | **0.998** | **1.000** | +0.002 |
| Decision Fidelity | 0.968 | 0.963 | -0.005 | 0.973 | 0.969 | -0.004 | **0.998** | **1.000** | +0.002 |
| Faithfulness | 0.814 | 0.813 | -0.001 | 0.815 | 0.812 | -0.003 | **0.840** | 0.843 | +0.003 |

---

## Bảng 2: SHAM không gamma (No γ)

| Class / Metric | Version cũ (Grad-CAM) | Version mới (Grad-CAM) | Δ | Version cũ (SHAM) | Version mới (SHAM) | Δ | Version cũ (SHAP) | Version mới (SHAP) | Δ |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **GLIOMA** ||||||||||
| Score Fidelity | 0.846 | 0.844 | -0.002 | 0.857 | 0.853 | -0.004 | **0.999** | 0.990 | **-0.009** |
| Decision Fidelity | 0.859 | 0.861 | +0.002 | 0.868 | 0.869 | +0.001 | **1.000** | 0.997 | -0.003 |
| Faithfulness | 0.366 | 0.357 | -0.009 | 0.373 | 0.374 | +0.001 | 0.392 | 0.382 | -0.010 |
| **MENINGIOMA** ||||||||||
| Score Fidelity | **0.999** | 0.998 | -0.001 | **0.999** | 0.998 | -0.001 | **1.000** | **1.000** | 0 |
| Decision Fidelity | **0.999** | 0.998 | -0.001 | **0.999** | 0.999 | 0 | **1.000** | **1.000** | 0 |
| Faithfulness | 0.718 | 0.722 | +0.004 | 0.725 | **0.733** | +0.008 | 0.663 | 0.682 | +0.019 |
| **PITUITARY** ||||||||||
| Score Fidelity | 0.604 | 0.601 | -0.003 | 0.605 | 0.618 | +0.013 | **0.950** | 0.958 | +0.008 |
| Decision Fidelity | 0.619 | 0.610 | -0.009 | 0.614 | 0.629 | +0.015 | **0.955** | 0.959 | +0.004 |
| Faithfulness | **0.903** | 0.891 | -0.012 | 0.902 | 0.888 | -0.014 | **0.907** | 0.902 | -0.005 |
| **NO_TUMOR** ||||||||||
| Score Fidelity | 0.962 | 0.958 | -0.004 | 0.965 | 0.963 | -0.002 | **0.998** | **1.000** | +0.002 |
| Decision Fidelity | 0.968 | 0.963 | -0.005 | 0.973 | 0.969 | -0.004 | **0.998** | **1.000** | +0.002 |
| Faithfulness | 0.814 | 0.813 | -0.001 | 0.815 | 0.811 | -0.004 | **0.840** | 0.843 | +0.003 |

---

## Nhận xét

### 1. Độ lớn thay đổi

- **Phần lớn Δ trong khoảng ±0.01**: đa số metric thay đổi rất ít.
- **Δ lớn nhất**: SHAP Score Fidelity trên Glioma giảm khoảng **0.009** (0.999 → 0.990), vẫn ở mức rất cao.
- **Độ ổn định tương đối**: Grad-CAM và SHAM thay đổi rất nhỏ (< 0.02) trên hầu hết class và metric.

### 2. Nguyên nhân khả dĩ

- **SHAP background từ train thay vì eval**: giảm data leakage, có thể làm thay đổi một chút SHAP attributions.
- **Không còn skip theo confidence/prediction**: version mới giữ cả mẫu khó (conf thấp, dự đoán sai), nên tập đánh giá “khó” hơn và có thể làm số liệu SHAP bớt cao.
- **Số mẫu khác nhau**: version cũ có thể có ít mẫu hơn (do skip), version mới dùng cố định 70 mẫu/class.

### 3. Kết luận

**Kết quả gần như không thay đổi đáng kể.** Các xu hướng chính vẫn giữ nguyên:

- SHAP vẫn mạnh nhất trên Score/Decision Fidelity (gần ~0.99–1.0).
- SHAM vẫn tương đương hoặc tốt hơn một chút so với Grad-CAM trên Faithfulness.
- Pituitary vẫn là class khó (Score Fidelity ~0.60) so với các class còn lại.

Việc sửa protocol (train background, bỏ skip) **không làm thay đổi kết luận khoa học**. Version mới nghiêm ngặt hơn về mặt phương pháp, nên nên dùng cho báo cáo chính thức.
