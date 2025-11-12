import matplotlib.pyplot as plt
import numpy as np

# 1. Define the data from your evaluation results
methods = ['Grad-CAM', 'SHAP', 'Grad-SHAP']

# Average IoU Scores
mean_iou_scores = [0.0618, 0.0175, 0.0909]

# Standard Deviations (for error bars)
std_devs = [0.07947, 0.03081, 0.11576]

# 2. Create the Bar Chart
plt.figure(figsize=(10, 6))

# Define colors for each bar
colors = ['#3498db', '#e74c3c', '#2ecc71'] # Blue, Red, Green

bars = plt.bar(methods, mean_iou_scores, yerr=std_devs, 
             capsize=7, color=colors, alpha=0.8,
             edgecolor='black', linewidth=1.5)

# 3. Add titles and labels (in English)
plt.title('Mean IoU Comparison of XAI Methods (Threshold = 0.5)', fontsize=16, fontweight='bold')
plt.xlabel('XAI Method', fontsize=12, fontweight='bold')
plt.ylabel('Average IoU Score (Higher is Better)', fontsize=12, fontweight='bold')

# Set Y-axis limits to better visualize the differences
# We add a little padding (e.g., 20%) above the max value
max_val = max(mean_iou_scores)
plt.ylim(0, max_val * 1.2) 

# 4. Add value labels on top of each bar
for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2.0, yval + 0.002, # Position slightly above the bar
             f'{yval:.4f}', 
             ha='center', va='bottom', 
             fontsize=11, fontweight='bold')

# 5. Add grid and layout adjustments
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()

# 6. Save the figure
output_filename = 'iou_comparison_barchart.png'
plt.savefig(output_filename, dpi=300)

print(f"Bar chart successfully saved to: {output_filename}")

# Optional: Display the plot
# plt.show()