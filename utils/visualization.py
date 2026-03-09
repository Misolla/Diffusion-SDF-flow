"""
Visualization Utilities

Functions for visualizing SDFs, point clouds, and meshes.
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import Optional, List
from pathlib import Path


def visualize_point_cloud(
    points: np.ndarray,
    colors: Optional[np.ndarray] = None,
    title: str = "Point Cloud",
    save_path: Optional[str] = None,
    figsize: tuple = (8, 8)
):
    """
    Visualize 3D point cloud using matplotlib.
    
    Args:
        points: (N, 3) point coordinates
        colors: (N, 3) RGB colors or (N,) scalar values
        title: Plot title
        save_path: Path to save figure
        figsize: Figure size
    """
    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(111, projection='3d')
    
    if colors is None:
        colors = points[:, 2]  # Color by z-coordinate
    
    scatter = ax.scatter(
        points[:, 0], points[:, 1], points[:, 2],
        c=colors, s=1, cmap='viridis'
    )
    
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title(title)
    
    # Equal aspect ratio
    max_range = np.abs(points).max()
    ax.set_xlim([-max_range, max_range])
    ax.set_ylim([-max_range, max_range])
    ax.set_zlim([-max_range, max_range])
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def visualize_sdf_slice(
    sdf_func,
    axis: str = 'z',
    slice_value: float = 0.0,
    resolution: int = 256,
    bounds: tuple = (-1, 1),
    title: str = "SDF Slice",
    save_path: Optional[str] = None
):
    """
    Visualize 2D slice of SDF.
    
    Args:
        sdf_func: Function that takes (N, 3) points, returns (N,) SDF
        axis: Axis to slice ('x', 'y', or 'z')
        slice_value: Value along slice axis
        resolution: Grid resolution
        bounds: Coordinate bounds
        title: Plot title
        save_path: Path to save figure
    """
    import torch
    
    # Create 2D grid
    lin = np.linspace(bounds[0], bounds[1], resolution)
    
    if axis == 'z':
        xx, yy = np.meshgrid(lin, lin)
        zz = np.full_like(xx, slice_value)
        grid = np.stack([xx, yy, zz], axis=-1).reshape(-1, 3)
    elif axis == 'y':
        xx, zz = np.meshgrid(lin, lin)
        yy = np.full_like(xx, slice_value)
        grid = np.stack([xx, yy, zz], axis=-1).reshape(-1, 3)
    else:  # x
        yy, zz = np.meshgrid(lin, lin)
        xx = np.full_like(yy, slice_value)
        grid = np.stack([xx, yy, zz], axis=-1).reshape(-1, 3)
    
    # Query SDF
    grid_tensor = torch.from_numpy(grid.astype(np.float32)).unsqueeze(0)
    if torch.cuda.is_available():
        grid_tensor = grid_tensor.cuda()
    
    with torch.no_grad():
        sdf_values = sdf_func(grid_tensor).cpu().numpy()
    
    sdf_image = sdf_values.reshape(resolution, resolution)
    
    # Plot
    fig, ax = plt.subplots(figsize=(8, 8))
    
    im = ax.imshow(
        sdf_image,
        extent=[bounds[0], bounds[1], bounds[0], bounds[1]],
        origin='lower',
        cmap='RdBu',
        vmin=-0.5, vmax=0.5
    )
    
    # Add zero contour
    ax.contour(
        sdf_image,
        levels=[0],
        colors='black',
        linewidths=2,
        extent=[bounds[0], bounds[1], bounds[0], bounds[1]]
    )
    
    plt.colorbar(im, ax=ax, label='SDF Value')
    ax.set_xlabel(['Y', 'X', 'X'][['x', 'y', 'z'].index(axis)])
    ax.set_ylabel(['Z', 'Z', 'Y'][['x', 'y', 'z'].index(axis)])
    ax.set_title(f"{title} ({axis}={slice_value:.2f})")
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def visualize_latent_space(
    latents: np.ndarray,
    labels: Optional[np.ndarray] = None,
    method: str = 'pca',
    title: str = "Latent Space",
    save_path: Optional[str] = None
):
    """
    Visualize high-dimensional latent space in 2D.
    
    Args:
        latents: (N, D) latent vectors
        labels: (N,) optional labels for coloring
        method: Dimensionality reduction method ('pca', 'tsne', 'umap')
        title: Plot title
        save_path: Path to save figure
    """
    from sklearn.decomposition import PCA
    
    if method == 'pca':
        reducer = PCA(n_components=2)
        coords = reducer.fit_transform(latents)
    elif method == 'tsne':
        from sklearn.manifold import TSNE
        reducer = TSNE(n_components=2, random_state=42)
        coords = reducer.fit_transform(latents)
    elif method == 'umap':
        import umap
        reducer = umap.UMAP(n_components=2, random_state=42)
        coords = reducer.fit_transform(latents)
    else:
        raise ValueError(f"Unknown method: {method}")
    
    # Plot
    fig, ax = plt.subplots(figsize=(10, 10))
    
    if labels is not None:
        scatter = ax.scatter(
            coords[:, 0], coords[:, 1],
            c=labels, cmap='tab10', s=10, alpha=0.7
        )
        plt.colorbar(scatter, ax=ax)
    else:
        ax.scatter(coords[:, 0], coords[:, 1], s=10, alpha=0.7)
    
    ax.set_xlabel('Component 1')
    ax.set_ylabel('Component 2')
    ax.set_title(f"{title} ({method.upper()})")
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def visualize_generation_grid(
    meshes: List,
    nrows: int = 2,
    ncols: int = 5,
    save_path: Optional[str] = None
):
    """
    Visualize grid of generated meshes.
    
    Args:
        meshes: List of mesh objects
        nrows: Number of rows
        ncols: Number of columns
        save_path: Path to save figure
    """
    fig = plt.figure(figsize=(4 * ncols, 4 * nrows))
    
    for idx, mesh in enumerate(meshes[:nrows * ncols]):
        ax = fig.add_subplot(nrows, ncols, idx + 1, projection='3d')
        
        vertices = mesh.vertices
        ax.scatter(
            vertices[:, 0], vertices[:, 1], vertices[:, 2],
            s=0.5, alpha=0.5
        )
        
        ax.set_xlim([-1, 1])
        ax.set_ylim([-1, 1])
        ax.set_zlim([-1, 1])
        ax.set_title(f"Shape {idx + 1}")
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()
