import matplotlib.pyplot as plt
import numpy as np

# 1. Define the data from your CSV
labels = ['Normal (N=71)', 'Stroke (N=70)']
mean_scores = [0.5495, 0.4795]
std_devs = [0.0630, 0.1117]

# 2. Create the Bar Chart
plt.figure(figsize=(8, 6))

# Define colors for each bar
colors = ['#3498db', '#e74c3c'] # Blue for Normal, Red for Stroke

bars = plt.bar(labels, mean_scores, yerr=std_devs, 
             capsize=7, color=colors, alpha=0.8,
             edgecolor='black', linewidth=1.5)

# 3. Add titles and labels (in English)
plt.title('Grad-SHAP Mean Focus Score by Class', fontsize=16, fontweight='bold')
plt.ylabel('Mean Focus Score (Higher is Better)', fontsize=12, fontweight='bold')
plt.xlabel('Image Class', fontsize=12, fontweight='bold')

# Set Y-axis limits
plt.ylim(0, max(mean_scores) + max(std_devs) + 0.1) 

# 4. Add value labels on top of each error bar
for bar in bars:
    yval = bar.get_height()
    # Find the corresponding std dev to place the label above the error bar
    std = std_devs[bars.index(bar)]
    plt.text(bar.get_x() + bar.get_width()/2.0, yval + std + 0.01, # Position above error bar
             f'{yval:.3f}', 
             ha='center', va='bottom', 
             fontsize=11, fontweight='bold')

# 5. Add grid and layout adjustments
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()

# 6. Save the figure
output_filename = 'focus_score_by_class_barchart.png'
plt.savefig(output_filename, dpi=300)

print(f"Bar chart successfully saved to: {output_filename}")

# Optional: Display the plot
# plt.show()