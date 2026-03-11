Các phương pháp XAI dựa trên feature map (Grad-CAM) hoạt động trên các layer cuối của mạng CNN. Ở các layer này, độ phân giải của feature map rất nhỏ so với ảnh gốc:

Ví dụ: Ảnh đầu vào là 224x224, feature map cuối cùng của ConvNeXt hoặc ResNet thường chỉ có kích thước 7x7.
Heatmap kích thước 7x7 này sau đó được nội suy (upsample - bilinear interpolation) để phóng to ngược lại kích thước 224x224 nhằm so sánh với Ground Truth (GT) mask.
Quá trình "thu nhỏ rồi phóng to" này làm mất đi các chi tiết góc cạnh, nhỏ lẻ của tổn thương (đặc biệt là các tổn thương phức tạp như trong ISLES hay BraTS). Do đó, dù mạng có dự đoán "hoàn hảo" ở mức 7x7, khi phóng to lên, nó vẫn sẽ bị lệch so với viền pixel thực tế của GT mask.

### 1. Cách tính Theoretical Best IoU
Để tính được ngưỡng IoU tối đa mà một phương pháp XAI (trên một kiến trúc model cụ thể) có thể đạt được, chúng ta sẽ mô phỏng lại quá trình biến dạng mặt không gian này trên chính Ground Truth mask:

Các bước thực hiện (Thuật toán mô phỏng):

- Lấy Ground Truth Mask gốc: Ở độ phân giải cao nhất (224x224).
- Downsample: Thu nhỏ GT mask này về đúng độ phân giải feature map của mô hình (7x7) bằng các phép gộp (Adaptive Average Pooling). Điều này mô phỏng thông tin tốt nhất mà mạng CNN có thể giữ được ở layer cuối.  Layer ngay sau CONV của cả ConvNext và ResNet101 đêu là AVG Pooling (có thể check)
- Upsample: Phóng to mask 7x7 đó ngược lại thành 224x224 bằng Bilinear Interpolation (giống hệt cách Grad-CAM phóng to heatmap).
- Binarize: Áp dụng ngưỡng threshold để biến mask nội suy mềm (soft mask) trở lại dạng nhị phân (binary mask). Quét qua tất cả threshold trong khoảng [0.05, 0.95, 0.05] để tìm global best.
- Tính toán IoU: So sánh mask đã qua "thu nhỏ - phóng to" này với GT mask gốc.
Điểm IoU thu được từ quá trình này chính là Theoretical Upper Bound (Ngưỡng giới hạn lý thuyết).



### 2. Công thức tìm Empirical Upper Bound (Theoretical Best IoU)

Thuật toán mô phỏng mức trần gồm 2 bước: Downsample (mô phỏng Spatial Bottleneck) và Upsample (mô phỏng Heatmap Projection).

**Phép mô phỏng Feature Map ($M_{soft}$):**
$$ M_{soft} = \text{Upsample}\Big( \text{Pool}\big(M_{GT}, \ (K \times K)\big), \ (H \times W) \Big) $$

Trong đó:
- $M_{GT}$: Ma trận Ground Truth gốc nhị phân kích thước $H \times W$ ($224 \times 224$).
- $\text{Pool}$: Phép gộp trung bình (Adaptive Average Pooling) đưa lưới về không gian $K \times K$ của Conv layer cuối ($7 \times 7$ cho ResNet/ConvNeXt).
- $\text{Upsample}$: Nội suy song tuyến (Bilinear Interpolation) để phóng to về lại kích thước $H \times W$.
- $M_{soft}$: Soft-mask (giá trị liên tục $\in [0, 1]$) mô phỏng heatmap hoàn hảo nhất.

**Phép nhị phân hóa (Binarization):**
Chuyển đổi soft-mask về dạng binary dựa trên ngưỡng $T$:
$$ \tilde{M}_T(i, j) = \begin{cases} 1 & \text{if } M_{soft}(i, j) \geq T \\ 0 & \text{otherwise} \end{cases} $$

**Định nghĩa Theoretical Best IoU ($IoU_{max}$):**
Giá trị Theoretiacal Best IoU của một Dataset $D$ (gồm $N$ mẫu bệnh lý) là giá trị IoU trung bình cực đại tìm được thông qua việc quét cấu hình ngưỡng $T \in \tau$ (với $\tau = \{0.05, 0.10, \dots, 0.95\}$):

$$ IoU_{max}(D) = \max_{T \in \tau} \left( \frac{1}{|D|} \sum_{x \in D} \frac{| \tilde{M}_T^{(x)} \cap M_{GT}^{(x)} |}{| \tilde{M}_T^{(x)} \cup M_{GT}^{(x)} |} \right) $$

---

### 3. Công thức Chuẩn hóa (Normalization)

Sau khi tính toán được ngưỡng $IoU_{max}(D)$ đặc trưng cho trần vật lý của mỗi tập dữ liệu, các điểm thô $IoU_{raw}$ của mô hình (tính bởi XAI) sẽ được chuẩn hóa (scale) về khoảng $[0, 1]$. 

**Công thức Normalization:**
$$ IoU_{norm} = \text{Clip}\left(\frac{IoU_{raw}}{IoU_{max}(D)}, 0, 1\right) $$

---

### 4. Kết quả

| $\alpha$ | Brain Stroke (ConvNeXt) | Brain Stroke (ResNet101) | BraTS2020 (ConvNeXt) | BraTS2020 (ResNet101) | BRISC2025 (ConvNeXt) | BRISC2025 (ResNet101) | ISLES2022 (ConvNeXt) | ISLES2022 (ResNet101) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 0.0 | 0.1309 | 0.0773 | 0.0269 | 0.0165 | 0.0277 | 0.0097 | 0.0270 | 0.0307 |
| 0.1 | 0.1577 | 0.1015 | 0.0401 | 0.0218 | 0.0336 | 0.0141 | 0.0340 | 0.0461 |
| 0.2 | 0.2097 | 0.1509 | 0.0694 | 0.0358 | 0.0438 | 0.0238 | 0.0568 | 0.0824 |
| 0.3 | 0.3249 | 0.2331 | 0.1529 | 0.0744 | 0.0643 | 0.0592 | 0.1393 | 0.0959 |
| 0.4 | 0.5192 | **0.3052** | 0.4830 | 0.1629 | 0.1143 | 0.1465 | 0.2576 | 0.0987 |
| 0.5 | **0.5648** | 0.2462 | **0.6871** | 0.2176 | 0.2536 | **0.2076** | 0.3018 | **0.0992** |
| 0.6 | 0.4531 | 0.2079 | 0.6795 | **0.2196** | 0.3868 | 0.2067 | **0.3060** | 0.0973 |
| 0.7 | 0.3865 | 0.1870 | 0.6412 | 0.2124 | **0.4159** | 0.1888 | 0.3009 | 0.0950 |
| 0.8 | 0.3491 | 0.1721 | 0.6041 | 0.2061 | 0.3997 | 0.1753 | 0.2962 | 0.0932 |
| 0.9 | 0.3301 | 0.1643 | 0.5798 | 0.2036 | 0.3883 | 0.1677 | 0.2934 | 0.0918 |
| 1.0 | 0.3236 | 0.1620 | 0.5711 | 0.2025 | 0.3818 | 0.1651 | 0.2925 | 0.0913 |
