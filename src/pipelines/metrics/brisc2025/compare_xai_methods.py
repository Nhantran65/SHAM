#!/usr/bin/env python3
"""
Compare XAI Methods for BRISC2025
Generates combined plots for Faithfulness, Fidelity, and AUC metrics.
"""

import argparse
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

def load_results(base_dir):
    fid_path = base_dir / "fidelity_faithfulness" / "full_results.csv"
    auc_path = base_dir / "insertion_deletion_auc" / "auc_results.csv"
    
    fid_df = pd.read_csv(fid_path) if fid_path.exists() else None
    auc_df = pd.read_csv(auc_path) if auc_path.exists() else None
    
    return fid_df, auc_df

def plot_bar_comparison(df, metric_col, title, output_path, y_label="Score"):
    if df is None: return
    
    plt.figure(figsize=(10, 6))
    sns.set_style("whitegrid")
    
    # Calculate means and errors
    summary = df.groupby('method')[metric_col].agg(['mean', 'std']).reset_index()
    
    # Plot
    colors = {'gradcam': '#3498db', 'shap': '#e74c3c', 'sham': '#2ecc71'}
    palette = [colors.get(m, '#95a5a6') for m in summary['method']]
    
    ax = sns.barplot(x='method', y='mean', data=summary, palette=palette, capsize=.1)
    
    # Add error bars manually via errorbar? Seaborn does it automatically with raw data
    # Let's use raw data for distribution
    # plt.clf()
    # ax = sns.barplot(x='method', y=metric_col, data=df, palette=colors, capsize=.1) // Seaborn handles CI automatically
    
    plt.title(title, fontsize=14, fontweight='bold')
    plt.xlabel('Method', fontsize=12)
    plt.ylabel(y_label, fontsize=12)
    plt.ylim(bottom=0)
    if 'AUC' in title or 'Score' in title:
        plt.ylim(0, 1.05)
        
    for container in ax.containers:
        ax.bar_label(container, fmt='%.3f', padding=3, fontweight='bold')
        
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", default="results/brisc2025")
    args = parser.parse_args()
    
    base_dir = Path(args.results_dir)
    fid_df, auc_df = load_results(base_dir)
    
    if fid_df is not None:
        print("[INFO] Plotting Faithfulness/Fidelity comparisons...")
        plot_bar_comparison(fid_df, 'faithfulness', 'Faithfulness Correlation (Spearman)', 
                          base_dir / "comparison_faithfulness.png")
        plot_bar_comparison(fid_df, 'score_fidelity', 'Score Fidelity (AUC)', 
                          base_dir / "comparison_score_fidelity.png")
        plot_bar_comparison(fid_df, 'decision_fidelity', 'Decision Fidelity (AUC)', 
                          base_dir / "comparison_decision_fidelity.png")
                          
    if auc_df is not None:
        print("[INFO] Plotting Insertion/Deletion AUC comparisons...")
        # Filter outliers if needed, consistent with script
        clean_auc = auc_df[auc_df['deletion_auc'] <= 0.75]
        
        plot_bar_comparison(clean_auc, 'insertion_auc', 'Insertion AUC (Higher is Better)', 
                          base_dir / "comparison_insertion_auc.png")
        plot_bar_comparison(clean_auc, 'deletion_auc', 'Deletion AUC (Lower is Better)', 
                          base_dir / "comparison_deletion_auc.png")

    print(f"[INFO] Comparison plots saved to {base_dir}")

if __name__ == "__main__":
    main()
