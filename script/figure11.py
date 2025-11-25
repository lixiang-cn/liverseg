import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib as mpl

mpl.rcParams['font.family'] = 'Arial'
mpl.rcParams['font.size'] = 10
mpl.rcParams['axes.linewidth'] = 1.0
mpl.rcParams['xtick.major.width'] = 1.0
mpl.rcParams['ytick.major.width'] = 1.0
mpl.rcParams['lines.linewidth'] = 1.5
mpl.rcParams['figure.facecolor'] = 'white' 
mpl.rcParams['axes.facecolor'] = '#f9f9f9' 
mpl.rcParams['grid.alpha'] = 0.3 

palette = sns.color_palette("husl", 8)[1:5] 

results_df = pd.read_csv('evaluation_results_our_predict.csv')

fig, axes = plt.subplots(1, 4, figsize=(16, 4), constrained_layout=True)

size_counts = results_df['size_category'].value_counts().reindex(
    ['small', 'medium', 'large', 'very_large'], fill_value=0)
bars = axes[0].bar(size_counts.index, size_counts.values, color=palette[0], edgecolor='k', linewidth=0.5)
axes[0].set_title('(A) Tumor Size Distribution', fontweight='bold')
axes[0].set_ylabel('Number of Tumors')
axes[0].tick_params(axis='x', rotation=45)
for bar in bars:
    height = bar.get_height()
    axes[0].text(bar.get_x() + bar.get_width() / 2., height + 0.5, int(height),
                 ha='center', va='bottom', fontsize=9, color='black')

size_order = ['small', 'medium', 'large', 'very_large']
dice_by_size = []
for size in size_order:
    if size in results_df['size_category'].values:
        dice_by_size.append(results_df[results_df['size_category'] == size]['dice'].mean())
    else:
        dice_by_size.append(0)

bars = axes[1].bar(size_order, dice_by_size, color=palette[1], edgecolor='k', linewidth=0.5)
axes[1].set_title('(B) Dice Score by Tumor Size', fontweight='bold')
axes[1].set_ylabel('Dice Score')
axes[1].tick_params(axis='x', rotation=45)
for bar in bars:
    height = bar.get_height()
    axes[1].text(bar.get_x() + bar.get_width() / 2., height + 0.005, f'{height:.3f}',
                 ha='center', va='bottom', fontsize=9, color='black')

scatter = axes[2].scatter(results_df['max_diameter_voxels'], results_df['dice'],
                          c=results_df['dice'], cmap='YlOrRd', alpha=0.7, s=30, edgecolors='k', linewidth=0.3)
axes[2].set_xlabel('Max Diameter (voxels)')
axes[2].set_ylabel('Dice Score')
axes[2].set_title('(C) Dice vs Tumor Diameter', fontweight='bold')
plt.colorbar(scatter, ax=axes[2], shrink=0.8, label='Dice Score') 

dice_data = [results_df[results_df['size_category'] == size]['dice'].values
             for size in size_order if size in results_df['size_category'].values]
valid_sizes = [size for size in size_order if size in results_df['size_category'].values]

if dice_data:
    boxprops = dict(facecolor=palette[3], edgecolor='k', linewidth=1.2)
    medianprops = dict(color='orange', linewidth=2)
    whiskerprops = dict(color='gray', linewidth=1.2)
    capprops = dict(color='gray', linewidth=1.2)

    bp = axes[3].boxplot(dice_data, labels=valid_sizes,
                         patch_artist=True, boxprops=boxprops,
                         medianprops=medianprops, whiskerprops=whiskerprops, capprops=capprops,
                         flierprops=dict(markerfacecolor='red', marker='o', markersize=5))
    axes[3].set_title('(D) Dice Score Distribution by Tumor Size', fontweight='bold')
    axes[3].set_ylabel('Dice Score')
    axes[3].tick_params(axis='x', rotation=45)

for ax in axes:
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(True, linestyle='--', linewidth=0.5, alpha=0.4)

plt.savefig('figure11.png', dpi=600, bbox_inches='tight', facecolor='white')
plt.show()
