# Table 5. IoU vs. mixing weight alpha across datasets and backbones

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

## Status

ConvNeXt and ResNet101 values are both from the new TP-gated alpha sweep protocol. Public table settings omit the internal heatmap threshold choices. ResNet101 columns use the same dataset-level threshold settings as the ConvNeXt table. Full ResNet101 sweep artifacts are stored in `results/resnet101_tp_gated_tau_alpha_sweep_20260705/`.
