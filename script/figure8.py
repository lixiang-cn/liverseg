import matplotlib.pyplot as plt
import numpy as np

models = [
    '3D U-Net', 'VNet', 'Att-UNet', 'SegResNet',
    'CodeBookUNet', 'VAEUNet', 'ResUnet', 'UNETR', 'Our Method'
]
params = [1.66, 45.6, 1.47, 1.18, 1.66, 7.79, 9.5, 121.55, 1.26]  # Params (M)
flops = [151.14, 1111.42, 140.46, 55.74, 151.14, 151.14, 572.93, 269.23, 113.87]  # FLOPS (G)
time = [0.0346, 0.1155, 0.0444, 0.0252, 0.0347, 0.0347, 0.0675, 0.0641, 0.0418]  # Time (s)

data = [params, flops, time]
labels = ['Params (M)', 'FLOPS (G)', 'Time (s)']
titles = ['(A) Model Parameters', '(B) Computational Complexity (FLOPS)', '(C) Inference Time']
colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22']

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

for i, (ax, data_list, label, title) in enumerate(zip(axes, data, labels, titles)):
    bars = ax.bar(models, data_list, color=colors, alpha=0.8, edgecolor='black', linewidth=0.5)
    ax.set_ylabel(label, fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.tick_params(axis='x', rotation=45, labelsize=10)
    ax.grid(axis='y', linestyle='--', alpha=0.7)

    for bar, value in zip(bars, data_list):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2., height,
                f'{value:.2f}',
                ha='center', va='bottom', fontsize=9)

plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.savefig('figure8.png', dpi=600, bbox_inches='tight')
plt.show()

