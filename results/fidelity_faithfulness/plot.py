import matplotlib.pyplot as plt
import numpy as np

# 1. Define the data from your evaluation results
metrics = ['Faithfulness Correlation', 'Score Fidelity', 'Decision Fidelity']

# Data for 'Stroke' (Advanced V3, N=65)
stroke_means = [0.6956, 0.9608, 0.9821]
stroke_stds = [0.1528, 0.0706, 0.0458]

# Data for 'Normal' (Advanced V3, N=70)
normal_means = [0.5997, 0.9058, 0.9183]
normal_stds = [0.2046, 0.1920, 0.2078]

# 2. Set up the plotting parameters
x = np.arange(len(metrics))  # The label locations [0, 1, 2]
width = 0.35  # The width of the bars

fig, ax = plt.subplots(figsize=(12, 7))

# 3. Plot the bars
# Plot 'Stroke' bars at position x - width/2
rects1 = ax.bar(x - width/2, stroke_means, width, 
                label='Stroke (N=65)', yerr=stroke_stds, 
                capsize=5, color='#e74c3c', alpha=0.8, 
                edgecolor='black')

# Plot 'Normal' bars at position x + width/2
rects2 = ax.bar(x + width/2, normal_means, width, 
                label='Normal (N=70)', yerr=normal_stds, 
                capsize=5, color='#3498db', alpha=0.8, 
                edgecolor='black')

# 4. Add titles, labels, and formatting
ax.set_ylabel('Score / AUC (Higher is Better)', fontsize=12, fontweight='bold')
ax.set_title('Grad-SHAP Quality & Fidelity Metrics (Advanced V3)', fontsize=16, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(metrics, fontsize=11)
ax.legend(fontsize=11)

# Set Y-axis limit from 0 to 1.1 for padding
ax.set_ylim(0, 1.1)

# Add horizontal grid lines for readability
ax.grid(axis='y', linestyle='--', alpha=0.7)

# Add value labels on top of each bar
ax.bar_label(rects1, padding=3, fmt='%.3f', fontsize=9)
ax.bar_label(rects2, padding=3, fmt='%.3f', fontsize=9)

fig.tight_layout()

# 5. Save the figure
output_filename = 'faithfulness_fidelity_grouped_barchart.png'
plt.savefig(output_filename, dpi=300)

print(f"Grouped bar chart successfully saved to: {output_filename}")

# Optional: Display the plot
# plt.show()