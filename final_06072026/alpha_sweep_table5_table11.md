# Final Alpha Sweep, Table 5, and Table 11

This package contains the final paper-facing alpha sweep figures and normalized IoU tables. Public figures and tables omit internal threshold settings.

## Alpha Sweep Figures

### ConvNeXt Combined

![ConvNeXt alpha sweep combined](figures/alpha_sweep_final_combined.png)

### ConvNeXt Per Dataset

![Brain Stroke ConvNeXt alpha sweep](figures/brain_stroke_alpha_sweep.png)

![BraTS2020 ConvNeXt alpha sweep](figures/brats2020_alpha_sweep.png)

![BRISC2025 ConvNeXt alpha sweep](figures/brisc2025_alpha_sweep.png)

![ISLES2022 ConvNeXt alpha sweep](figures/isles2022_alpha_sweep.png)

### ResNet101 Combined

![ResNet101 alpha sweep combined](figures/resnet101_alpha_sweep_final_combined.png)

### ResNet101 Per Dataset

![Brain Stroke ResNet101 alpha sweep](figures/resnet101_alpha_sweep_brain_stroke.png)

![BraTS2020 ResNet101 alpha sweep](figures/resnet101_alpha_sweep_brats2020.png)

![BRISC2025 ResNet101 alpha sweep](figures/resnet101_alpha_sweep_brisc2025.png)

![ISLES2022 ResNet101 alpha sweep](figures/resnet101_alpha_sweep_isles2022.png)

## Table 5. IoU vs. Mixing Weight Alpha

TP-gated, TP-row scalar normalized mean IoU. Best available values are in bold.

| alpha | Brain Stroke ConvNeXt | Brain Stroke ResNet101 | BraTS2020 ConvNeXt | BraTS2020 ResNet101 | BRISC2025 ConvNeXt | BRISC2025 ResNet101 | ISLES2022 ConvNeXt | ISLES2022 ResNet101 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.0 | 0.0586 | 0.0280 | 0.0166 | 0.0171 | 0.0198 | 0.0111 | 0.0299 | 0.0134 |
| 0.1 | 0.0685 | 0.0389 | 0.0239 | 0.0228 | 0.0237 | 0.0172 | 0.0408 | 0.0127 |
| 0.2 | 0.0943 | 0.0645 | 0.0376 | 0.0350 | 0.0313 | 0.0310 | 0.0658 | 0.0181 |
| 0.3 | 0.1484 | 0.1198 | 0.0792 | 0.0677 | 0.0498 | 0.0669 | 0.2059 | 0.0351 |
| 0.4 | 0.2830 | 0.2271 | 0.2716 | 0.1622 | 0.1144 | 0.1418 | 0.3507 | 0.1157 |
| 0.5 | **0.4131** | **0.2304** | 0.6048 | 0.2981 | 0.2127 | **0.2292** | **0.3803** | 0.1515 |
| 0.6 | 0.4110 | 0.1939 | **0.7221** | 0.3244 | 0.2723 | 0.2069 | 0.3751 | 0.1741 |
| 0.7 | 0.3435 | 0.1745 | 0.6942 | **0.3247** | **0.2882** | 0.1826 | 0.3594 | 0.1786 |
| 0.8 | 0.3046 | 0.1630 | 0.6495 | 0.3182 | 0.2851 | 0.1680 | 0.3489 | **0.1792** |
| 0.9 | 0.2851 | 0.1573 | 0.6192 | 0.3109 | 0.2801 | 0.1602 | 0.3443 | 0.1779 |
| 1.0 | 0.2790 | 0.1556 | 0.6109 | 0.3077 | 0.2770 | 0.1574 | 0.3427 | 0.1779 |

## Table 11. ConvNeXt Class-wise Normalized IoU

TP-row scalar normalized mean IoU. `Reference IoU (raw)` is the denominator used for normalization; `Reference` is normalized to 1.000. Best value among Grad-CAM, SHAP, and SHAM is in bold.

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

## Source Artifacts

- Alpha sweep figures and Table 5 source: `results/paper_alpha_sweep_final_no_threshold_20260705/`
- Reference IoU debug source: `results/reference_iou_debug_20260706/`
- Table 11 source: `results/paper_alpha_sweep_final_no_threshold_20260705/table11_convnext_reference_iou_no_threshold.md`
