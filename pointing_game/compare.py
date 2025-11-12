import pandas as pd
import matplotlib.pyplot as plt

# 1. Define your results data
# This is the data you provided from the 4 test runs
data = {
    'Tolerance Radius': [1, 5, 10, 20],
    'Grad-CAM': [0.1875, 0.2656, 0.4219, 0.6406],
    'SHAP': [0.3281, 0.3594, 0.3906, 0.5312],
    'Grad-SHAP': [0.3906, 0.4844, 0.5156, 0.6562]
}

# 2. Create a pandas DataFrame for easy management and plotting
df = pd.DataFrame(data)
df = df.set_index('Tolerance Radius') # Set Radius as the index (X-axis)

print("Data to be plotted:")
print(df)
print("-" * 40)

# 3. Create the line plot
plt.figure(figsize=(10, 6))

# Plot each line for each method
# Main method (Grad-SHAP) is solid and prominent
plt.plot(df.index, df['Grad-SHAP'], label='Grad-SHAP (Ours)', color='green', marker='o', linewidth=2.5, markersize=8)

# Baseline methods are dashed or dotted
plt.plot(df.index, df['Grad-CAM'], label='Grad-CAM', color='blue', marker='s', linestyle='--', alpha=0.7)
plt.plot(df.index, df['SHAP'], label='SHAP', color='red', marker='^', linestyle=':', alpha=0.7)

# 4. Customize and style the plot
plt.title('Pointing Game (S-PT) Sensitivity vs. Tolerance Radius', fontsize=16, fontweight='bold')
plt.xlabel('Tolerance Radius (pixels)', fontsize=12)
plt.ylabel('Hit Rate (Higher is Better)', fontsize=12)

# Ensure X-axis ticks match your radius values
plt.xticks([1, 5, 10, 20])

# Set Y-axis limit from 0 to 1 (since Hit Rate is a percentage)
plt.ylim(0, 1.0)

# Add grid and legend
plt.grid(True, linestyle='--', alpha=0.6)
plt.legend(fontsize=11, loc='best')

# Add value labels to the main "Grad-SHAP" line for clarity
for radius, hit_rate in df['Grad-SHAP'].items():
    plt.text(radius, hit_rate + 0.02, f'{hit_rate:.3f}', 
             horizontalalignment='center', color='green', fontweight='bold')

plt.tight_layout() # Adjust layout to prevent clipping

# 5. Save the plot to a file
output_filename = 'pointing_game_sensitivity_analysis.png'
plt.savefig(output_filename, dpi=300)

print(f"Plot successfully saved to: {output_filename}")

# Optional: display the plot (may be disabled in some environments)
# plt.show()