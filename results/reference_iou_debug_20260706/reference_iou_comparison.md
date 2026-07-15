# Reference IoU Debug For Table 11

ConvNeXt test subset, TP-row reference IoU. Thresholds are debug metadata.

| dataset | target_class | tau | feature_map_size | n_positive | n_tp | old_theoretical_max_iou | new_reference_iou_tp | delta_abs | delta_pct | new_reference_iou_all_positive |
| :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| brain_stroke | stroke | 0.500000 | 7x7 | 63 | 60 | 0.306900 | 0.382843 | 0.075943 | 24.745231 | 0.371945 |
| brats2020 | has_tumor | 0.500000 | 7x7 | 63 | 56 | 0.502000 | 0.508693 | 0.006693 | 1.333253 | 0.479847 |
| brisc2025 | glioma | 0.500000 | 7x7 | 63 | 62 | 0.466900 | 0.486558 | 0.019658 | 4.210244 | 0.487889 |
| brisc2025 | meningioma | 0.500000 | 7x7 | 63 | 62 | 0.570600 | 0.547223 | -0.023377 | -4.096953 | 0.542741 |
| brisc2025 | pituitary | 0.500000 | 7x7 | 63 | 61 | 0.379900 | 0.363033 | -0.016867 | -4.439816 | 0.368831 |
| isles2022 | lesion | 0.400000 | 7x7 | 63 | 43 | 0.214700 | 0.176406 | -0.038294 | -17.836125 | 0.145330 |
