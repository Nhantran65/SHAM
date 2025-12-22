import pandas as pd
import matplotlib.pyplot as plt
import os
from pathlib import Path

def create_sensitivity_chart(base_dir, radii):
    results = []

    # 1. Đọc dữ liệu từ các thư mục
    for r in radii:
        csv_path = Path(base_dir) / f"pointing_game_radius_{r}" / "pointing_game_results.csv"
        if csv_path.exists():
            df_r = pd.read_csv(csv_path, index_col=0) # Đọc và lấy cột đầu làm index (Grad-CAM, SHAP...)
            results.append({
                'Radius': r,
                'Grad-CAM': df_r.loc['Grad-CAM', 'mean_hit_rate'],
                'SHAP': df_r.loc['SHAP', 'mean_hit_rate'],
                'Grad-SHAP': df_r.loc['Grad-SHAP', 'mean_hit_rate']
            })
        else:
            print(f"[WARN] Không tìm thấy file: {csv_path}")

    if not results:
        print("[ERROR] Không có dữ liệu để vẽ!")
        return

    # 2. Chuyển thành DataFrame để vẽ
    df = pd.DataFrame(results).sort_values('Radius')
    df = df.set_index('Radius')

    print("Dữ liệu thực tế thu thập được:")
    print(df)
    print("-" * 40)

    # 3. Vẽ biểu đồ
    plt.figure(figsize=(11, 7), dpi=300)
    
    # Vẽ đường Grad-SHAP (Nổi bật nhất)
    plt.plot(df.index, df['Grad-SHAP'], label='Grad-SHAP (Ours)', 
             color='#2ecc71', marker='o', linewidth=3, markersize=10, zorder=5)

    # Vẽ các đường Baseline
    plt.plot(df.index, df['Grad-CAM'], label='Grad-CAM', 
             color='#3498db', marker='s', linestyle='--', linewidth=2, alpha=0.8)
    plt.plot(df.index, df['SHAP'], label='SHAP', 
             color='#e74c3c', marker='^', linestyle=':', linewidth=2, alpha=0.8)

    # 4. Tinh chỉnh giao diện (Styling)
    plt.title('Pointing Game (S-PT) Sensitivity Analysis', fontsize=18, fontweight='bold', pad=20)
    plt.xlabel('Tolerance Radius (pixels)', fontsize=14, fontweight='bold')
    plt.ylabel('Hit Rate (Higher is Better)', fontsize=14, fontweight='bold')
    
    plt.xticks(radii, fontsize=12)
    plt.yticks([i/10 for i in range(11)], fontsize=12)
    plt.ylim(0, 1.05)
    plt.xlim(min(radii)-1, max(radii)+1)
    
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.legend(fontsize=12, loc='lower right', frameon=True, shadow=True)

    # Thêm nhãn giá trị cho Grad-SHAP
    for r, val in df['Grad-SHAP'].items():
        plt.text(r, val + 0.02, f'{val:.2f}', 
                 ha='center', color='#27ae60', fontweight='bold', fontsize=11)

    # Thêm ghi chú vùng ổn định
    plt.axvspan(10, 20, color='gray', alpha=0.1, label='Saturation Zone')

    plt.tight_layout()
    
    # 5. Lưu file
    output_name = 'pointing_game_final_comparison.png'
    plt.savefig(output_name)
    print(f"\n[SUCCESS] Đã lưu biểu đồ so sánh tại: {output_name}")

if __name__ == "__main__":
    # Danh sách các bán kính bạn đã chạy
    target_radii = [1, 5, 10, 15, 20]
    current_dir = "/root/kiet/fun/results/pointing_game"
    
    create_sensitivity_chart(current_dir, target_radii)