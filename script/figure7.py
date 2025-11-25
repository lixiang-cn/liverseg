import matplotlib.pyplot as plt
import matplotlib as mpl

resolutions = ['group1', 'group2', 'group3', 'group4']

liver_data = {
    'DICE': [0.9155, 0.9370, 0.9228, 0.9093],
    'RVD': [0.0971, 0.0609, 0.0756, 0.1112],
    'ASD': [2.6580, 1.9238, 2.1874, 2.1045],
    'HD': [14.6751, 8.7884, 9.4879, 9.1701]
}

tumor_data = {
    'DICE': [0.4012, 0.4655, 0.4427, 0.3803],
    'RVD': [0.6265, 0.6139, 0.7381, 1.2987],
    'ASD': [18.2637, 12.7640, 14.2407, 17.5570],
    'HD': [39.6404, 34.8104, 36.3683, 39.7560]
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

color_liver = '#2E8B57'  
color_tumor = '#CD2626'  

subfig_labels = ['(A)', '(B)', '(C)', '(D)']

for i, metric in enumerate(metrics):
    ax = axes[i]
    ax.plot(resolutions, liver_data[metric], marker='o', color=color_liver, linewidth=2.2, markersize=7, label='Liver')
    ax.plot(resolutions, tumor_data[metric], marker='s', color=color_tumor, linewidth=2.2, markersize=7, label='Tumor')

    # ax.set_xscale('log')
    ax.set_xticks(resolutions) 
    ax.set_xticklabels(resolutions) 
    ax.tick_params(axis='x', which='minor', bottom=False)

    ax.grid(True, linestyle='--', alpha=0.5)
    ax.set_ylabel(metric_labels[metric], fontsize=12)
    ax.set_title(f'{subfig_labels[i]} {metric_labels[metric]}', fontsize=14, fontweight='bold')
    ax.legend(loc='best')

plt.tight_layout(pad=1.5, w_pad=1.5, h_pad=1.5)

plt.savefig('figure7.png', dpi=600, bbox_inches='tight')

plt.show()
