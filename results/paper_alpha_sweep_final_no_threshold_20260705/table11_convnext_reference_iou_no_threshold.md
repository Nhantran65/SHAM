# Table 11 - ConvNeXt Class-wise Normalized IoU

TP-row scalar normalized mean IoU. `Reference IoU (raw)` is the denominator used for normalization; `Reference` is normalized to 1.000. Threshold settings are intentionally omitted from this paper-facing table.

| Section | Dataset | Target Class | Reference IoU (raw) | Reference | Grad-CAM | SHAP | SHAM |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Negative / no-lesion classes | Brain Stroke | Normal | N/A | N/A | N/A | N/A | N/A |
| Negative / no-lesion classes | BraTS2020 | No Tumor | N/A | N/A | N/A | N/A | N/A |
| Negative / no-lesion classes | BRISC2025 | No Tumor | N/A | N/A | N/A | N/A | N/A |
| Negative / no-lesion classes | ISLES2022 | Normal | N/A | N/A | N/A | N/A | N/A |
| Lesion-positive classes | Brain Stroke | Stroke | 0.3828 | 1.0000 | 0.2790 | 0.0586 | **0.4131** |
| Lesion-positive classes | BraTS2020 | Tumor | 0.5087 | 1.0000 | 0.6109 | 0.0166 | **0.7221** |
| Lesion-positive classes | BRISC2025 | Glioma | 0.4866 | 1.0000 | 0.1653 | 0.0078 | **0.1661** |
| Lesion-positive classes | BRISC2025 | Meningioma | 0.5472 | 1.0000 | 0.6534 | 0.0348 | **0.6859** |
| Lesion-positive classes | BRISC2025 | Pituitary | 0.3630 | 1.0000 | 0.0122 | **0.0166** | 0.0126 |
| Lesion-positive classes | ISLES2022 | Stroke | 0.1764 | 1.0000 | 0.3427 | 0.0299 | **0.3803** |
