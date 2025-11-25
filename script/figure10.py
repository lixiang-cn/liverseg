import os
import numpy as np
import nibabel as nib
from pathlib import Path
from collections import defaultdict
import pandas as pd
from scipy import ndimage
from skimage import measure


class LiSTTumorAnalyzer:
    def __init__(self, data_root):
        self.data_root = Path(data_root)
        self.test_dir = self.data_root / "test"
        self.label_dir = self.test_dir / "labels"  
    def load_tumor_mask(self, case_id):
        label_path = self.label_dir / f"{case_id}.nii.gz"
        if not label_path.exists():
            label_path = self.label_dir / f"segmentation-{case_id}.nii.gz"
        if not label_path.exists():
            raise FileNotFoundError(f"Label file not found: {label_path}")

        nii_img = nib.load(str(label_path))
        label_array = nii_img.get_fdata().astype(np.int32)

        return label_array, nii_img.header.get_zooms()[:3]

    def extract_tumor_components(self, label_array):
        tumor_mask = (label_array == 2).astype(np.uint8)
        labeled_array, num_components = ndimage.label(tumor_mask)
        tumor_components = {}
        for component_id in range(1, num_components + 1):
            component_mask = (labeled_array == component_id)
            tumor_components[component_id] = component_mask

        return tumor_components

    def calculate_tumor_volume(self, tumor_mask, voxel_spacing):
        voxel_volume = np.prod(voxel_spacing)
        tumor_volume = np.sum(tumor_mask) * voxel_volume
        return tumor_volume

    def calculate_tumor_dimensions(self, tumor_mask, voxel_spacing):
        coords = np.where(tumor_mask)
        if len(coords[0]) == 0:
            return {'depth': 0, 'height': 0, 'width': 0, 'max_diameter': 0}

        d_min, d_max = coords[0].min(), coords[0].max()
        h_min, h_max = coords[1].min(), coords[1].max()
        w_min, w_max = coords[2].min(), coords[2].max()

        depth_size = (d_max - d_min + 1) * voxel_spacing[2]
        height_size = (h_max - h_min + 1) * voxel_spacing[1]
        width_size = (w_max - w_min + 1) * voxel_spacing[0]

        max_diameter = np.sqrt(depth_size ** 2 + height_size ** 2 + width_size ** 2)

        return {
            'depth': depth_size,
            'height': height_size,
            'width': width_size,
            'max_diameter': max_diameter
        }

    def calculate_tumor_sphericity(self, tumor_mask):
        volume = np.sum(tumor_mask)
        if volume == 0:
            return 0
        surface_mask = ndimage.binary_dilation(tumor_mask) ^ tumor_mask
        surface_area = np.sum(surface_mask)

        if surface_area == 0:
            return 0
        sphericity = (np.pi ** (1 / 3) * (6 * volume) ** (2 / 3)) / surface_area
        return sphericity

    def analyze_test_set(self, output_csv=None):
        tumor_data = []
        label_files = list(self.label_dir.glob("*.nii.gz"))
        case_ids = [f.stem.replace('.nii', '').replace('segmentation-', '')
                    for f in label_files]

        print(f"Found {len(case_ids)} cases in test set")

        for case_id in case_ids:
            try:
                label_array, voxel_spacing = self.load_tumor_mask(case_id)
                tumor_components = self.extract_tumor_components(label_array)

                if not tumor_components:
                    print(f"No tumors found in case {case_id}")
                    continue

                for comp_id, tumor_mask in tumor_components.items():
                    volume = self.calculate_tumor_volume(tumor_mask, voxel_spacing)
                    dimensions = self.calculate_tumor_dimensions(tumor_mask, voxel_spacing)
                    sphericity = self.calculate_tumor_sphericity(tumor_mask)

                    tumor_info = {
                        'case_id': case_id,
                        'tumor_id': comp_id,
                        'volume_mm3': volume,
                        'volume_ml': volume / 1000, 
                        'depth_mm': dimensions['depth'],
                        'height_mm': dimensions['height'],
                        'width_mm': dimensions['width'],
                        'max_diameter_mm': dimensions['max_diameter'],
                        'sphericity': sphericity,
                        'voxel_count': np.sum(tumor_mask),
                        'voxel_spacing': str(voxel_spacing)
                    }
                    tumor_data.append(tumor_info)

            except Exception as e:
                print(f"Error processing case {case_id}: {str(e)}")
                continue
        df = pd.DataFrame(tumor_data)

        if output_csv:
            df.to_csv(output_csv, index=False)
            print(f"Results saved to {output_csv}")

        return df

    def get_tumor_statistics(self, df):
        if df.empty:
            return {}

        stats = {
            'total_tumors': len(df),
            'cases_with_tumors': df['case_id'].nunique(),
            'volume_stats': {
                'mean_ml': df['volume_ml'].mean(),
                'median_ml': df['volume_ml'].median(),
                'std_ml': df['volume_ml'].std(),
                'min_ml': df['volume_ml'].min(),
                'max_ml': df['volume_ml'].max(),
                'percentiles': {
                    '10%': df['volume_ml'].quantile(0.1),
                    '25%': df['volume_ml'].quantile(0.25),
                    '75%': df['volume_ml'].quantile(0.75),
                    '90%': df['volume_ml'].quantile(0.9)
                }
            },
            'diameter_stats': {
                'mean_mm': df['max_diameter_mm'].mean(),
                'median_mm': df['max_diameter_mm'].median(),
                'min_mm': df['max_diameter_mm'].min(),
                'max_mm': df['max_diameter_mm'].max()
            }
        }

        return stats

    def plot_tumor_size_distribution(self, df, save_path="figure10.png", dpi=600):
        import matplotlib.pyplot as plt
        import matplotlib as mp

        mpl.rcParams['font.family'] = 'Arial'
        mpl.rcParams['font.size'] = 10
        mpl.rcParams['axes.linewidth'] = 1.0
        mpl.rcParams['xtick.major.width'] = 1.0
        mpl.rcParams['ytick.major.width'] = 1.0
        mpl.rcParams['lines.linewidth'] = 1.5

        fig, axes = plt.subplots(1, 4, figsize=(16, 4))  
        tumor_counts = df['case_id'].value_counts()
        unique_counts = np.unique(tumor_counts)
        counts_hist = [np.sum(tumor_counts == c) for c in unique_counts]
        x_pos = np.arange(len(unique_counts)) 
        bars = axes[0].bar(x_pos, counts_hist, color='#D65F5F', alpha=0.7, edgecolor='black', linewidth=0.5)
        axes[0].set_xlabel('Number of Tumors', fontsize=11, fontweight='bold')
        axes[0].set_ylabel('Number of Cases', fontsize=11, fontweight='bold')
        axes[0].set_title('(A)Tumors per Case Distribution', fontsize=12, fontweight='bold', pad=10)
        axes[0].grid(True, linestyle='--', alpha=0.3, axis='y')  
        axes[0].set_xticks(x_pos) 
        axes[0].set_xticklabels(unique_counts) 
        axes[1].hist(df['volume_ml'], bins=30, color='#4C72B0', alpha=0.7, edgecolor='black', linewidth=0.5)
        axes[1].set_xlabel('Volume (mL)', fontsize=11, fontweight='bold')
        axes[1].set_ylabel('Frequency', fontsize=11, fontweight='bold')
        axes[1].set_title('(B)Tumor Volume Distribution', fontsize=12, fontweight='bold', pad=10)
        axes[1].grid(True, linestyle='--', alpha=0.3)
        axes[2].hist(df['max_diameter_mm'], bins=30, color='#55A868', alpha=0.7, edgecolor='black', linewidth=0.5)
        axes[2].set_xlabel('Max Diameter (mm)', fontsize=11, fontweight='bold')
        axes[2].set_ylabel('Frequency', fontsize=11, fontweight='bold')
        axes[2].set_title('(C)Tumor Max Diameter Distribution', fontsize=12, fontweight='bold', pad=10)
        axes[2].grid(True, linestyle='--', alpha=0.3)
        scatter = axes[3].scatter(df['max_diameter_mm'], df['volume_ml'],
                                  c=df['volume_ml'], cmap='viridis', alpha=0.6, s=40, edgecolors='k', linewidth=0.3)
        axes[3].set_xlabel('Max Diameter (mm)', fontsize=11, fontweight='bold')
        axes[3].set_ylabel('Volume (mL)', fontsize=11, fontweight='bold')
        axes[3].set_title('(D)Volume vs Max Diameter', fontsize=12, fontweight='bold', pad=10)
        axes[3].grid(True, linestyle='--', alpha=0.3)
        cbar = plt.colorbar(scatter, ax=axes[3], shrink=0.8)
        plt.tight_layout(pad=1.5, w_pad=1.5, h_pad=1.5)
        if save_path:
            plt.savefig(save_path, dpi=dpi, bbox_inches='tight', format='png')
            print(f"Figure10 saved to: {save_path}")
        plt.show()
