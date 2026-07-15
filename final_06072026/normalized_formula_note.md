# Normalized IoU Formula Note

The final alpha sweep and Table 11 use **TP-row scalar normalized mean IoU**.

For each dataset/class \(c\), define the true-positive set:

$$
T_c = \{\, i \mid y_i = c \ \land\ \hat{y}_i = c \,\}.
$$

For each true-positive image \(i\), compute the raw IoU of method \(m\):

$$
\operatorname{IoU}_{m,i}.
$$

The reference IoU is computed from the ground-truth mask only:

$$
\operatorname{RefIoU}_i(\tau)
=
\operatorname{IoU}
\left(
  \operatorname{Upsample}
  \left(
    \operatorname{Pool}(M_i, K \times K)
  \right),
  M_i;
  \tau
\right).
$$

Here, \(M_i\) is the ground-truth lesion mask, \(K \times K\) is the inferred target-layer feature-map size, and \(\tau\) is the heatmap binarization threshold. In the current ConvNeXt/ResNet runs, \(K \times K = 7 \times 7\).

The class-wise normalized score is:

$$
\operatorname{nIoU}_{m,c}
=
\frac{
  \frac{1}{|T_c|}
  \sum_{i \in T_c}
  \operatorname{IoU}_{m,i}
}{
  \frac{1}{|T_c|}
  \sum_{i \in T_c}
  \operatorname{RefIoU}_i
}.
$$

Equivalent short form:

$$
\operatorname{nIoU}
=
\frac{
  \operatorname{mean}_{i \in T_c}(\operatorname{raw\ IoU}_i)
}{
  \operatorname{mean}_{i \in T_c}(\operatorname{Reference\ IoU}_i)
}.
$$

Notes:

- The denominator is computed on **TP rows**, not all positive rows.
- `Reference IoU (raw)` is the denominator.
- `Reference` in Table 11 is normalized to `1.000`.
- Grad-CAM, SHAP, and SHAM columns are normalized scores.
- `Reference IoU` is a normalization reference, not an absolute theoretical upper bound.
