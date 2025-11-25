import matplotlib.pyplot as plt
import matplotlib as mpl

resolutions = [16, 32, 64, 128, 256]

liver_data = {
    'DICE': [0.9196, 0.9312, 0.9370, 0.9180, 0.9166],
    'RVD': [0.0900, 0.0891, 0.0609, 0.1000, 0.0951],
    'ASD': [2.4993, 2.0249, 1.9238, 2.5426, 2.4437],
    'HD': [10.6233, 9.8004, 8.7884, 11.8912, 12.1632]
}

tumor_data = {
    'DICE': [0.3705, 0.3839, 0.4655, 0.3761, 0.3510],
    'RVD': [1.2413, 0.9913, 0.6139, 1.4476, 2.4981],
    'ASD': [17.3535, 14.4667, 12.7640, 20.6830, 22.1185],
    'HD': [37.4555, 39.5259, 34.8104, 44.5535, 49.6126]
}

metrics = ['DICE', 'RVD', 'ASD', 'HD']
metric_labels = {
    'DICE': 'Dice Coefficient (DICE)',
    'RVD': 'Relative Volume Difference (RVD)',
    'ASD': 'Average Surface Distance (ASD)',
    'HD': 'Hausdorff Distance (HD)'
}

mpl.rcParams['font.family'] = 'Arial'
mpl.rcParams['font.size'] = 10
mpl.rcParams['axes.linewidth'] = 1.0
mpl.rcParams['xtick.major.width'] = 1.0
mpl.rcParams['ytick.major.width'] = 1.0
mpl.rcParams['lines.linewidth'] = 1.5

fig, axes = plt.subplots(1, 4, figsize=(16, 4)) 

axes = axes.flatten()

color_liver = '#2E8B57'  # SeaGreen
color_tumor = '#CD2626'  # Firebrick

subfig_labels = ['(A)', '(B)', '(C)', '(D)']

for i, metric in enumerate(metrics):
    ax = axes[i]

    ax.plot(resolutions, liver_data[metric], marker='o', color=color_liver, linewidth=2.2, markersize=7, label='Liver')
    ax.plot(resolutions, tumor_data[metric], marker='s', color=color_tumor, linewidth=2.2, markersize=7, label='Tumor')

    ax.set_xscale('log')
    ax.set_xticks(resolutions) 
    ax.set_xticklabels(resolutions)  

    ax.tick_params(axis='x', which='minor', bottom=False)

    ax.grid(True, linestyle='--', alpha=0.5)
    ax.set_xlabel('K', fontsize=12)
    ax.set_ylabel(metric_labels[metric], fontsize=12)
    ax.set_title(f'{subfig_labels[i]} {metric_labels[metric]}', fontsize=14, fontweight='bold')
    ax.legend(loc='best')

plt.tight_layout(pad=1.5, w_pad=1.5, h_pad=1.5)

plt.savefig('figure5.png', dpi=600, bbox_inches='tight')

plt.show()
