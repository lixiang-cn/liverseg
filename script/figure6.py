import torch
import numpy as np
import umap
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import ImageGrid
from dataset import Dataset
from torch.utils.data import DataLoader
import os
import net.UnetWithMCEwithCMwithGFRM

def visualize_codebook_prototypes_umap(
    model_paths, 
    lambda_values,
    num_embeddings,
    embedding_dim, 
    save_path=None,
    random_state=42
):
    if len(model_paths) != len(lambda_values):
        raise ValueError("Number of model paths must match number of lambda values.")

    n_models = len(model_paths)
    fig, axes = plt.subplots(1, n_models, figsize=(5 * n_models, 4))
    if n_models == 1:
        axes = [axes]

    umap_reducer = umap.UMAP(n_components=2, random_state=random_state)
    dummy_model = None

    for i, (path, lam) in enumerate(zip(model_paths, lambda_values)):
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        if 'model' in checkpoint:
             state_dict = checkpoint['model']
        else:
             state_dict = checkpoint
        
        dummy_model = UnetWithMCEwithCMwithGFRM()
        dummy_model.load_state_dict(state_dict, strict=True) 
        codebook_embeddings = dummy_model.vq.embedding.weight.data.cpu().numpy()
        embedding_2d = umap_reducer.fit_transform(codebook_embeddings)
        scatter = axes[i].scatter(embedding_2d[:, 0], embedding_2d[:, 1], s=20, alpha=0.7)
        axes[i].set_title(f'CodeBook Prototypes\n')
        axes[i].set_xlabel('UMAP 1')
        axes[i].set_ylabel('UMAP 2')
        axes[i].grid(True, linestyle='--', alpha=0.6)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Figure 6 saved to {save_path}")
    else:
        plt.show()
