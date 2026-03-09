"""
Mesh Utilities

Functions for extracting meshes from SDFs using Marching Cubes,
and saving/loading mesh files.
"""

import torch
import numpy as np
from typing import Callable, Optional, Tuple
from pathlib import Path


def create_grid(
    resolution: int = 128,
    bounds: Tuple[float, float] = (-1.0, 1.0)
) -> np.ndarray:
    """
    Create a 3D grid of query points.
    
    Args:
        resolution: Number of points per dimension
        bounds: (min, max) coordinate bounds
    
    Returns:
        (resolution^3, 3) array of coordinates
    """
    lin = np.linspace(bounds[0], bounds[1], resolution)
    xx, yy, zz = np.meshgrid(lin, lin, lin, indexing='ij')
    grid = np.stack([xx, yy, zz], axis=-1).reshape(-1, 3)
    return grid.astype(np.float32)


def extract_mesh_marching_cubes(
    sdf_func: Callable,
    resolution: int = 128,
    bounds: Tuple[float, float] = (-1.0, 1.0),
    level: float = 0.0,
    device: str = "cuda",
    batch_size: int = 65536
) -> Optional[object]:
    """
    Extract mesh from SDF function using Marching Cubes.
    
    Args:
        sdf_func: Function that takes (N, 3) points and returns (N,) SDF values
        resolution: Grid resolution
        bounds: Coordinate bounds
        level: Isosurface level (0 for SDF)
        device: Device for computation
        batch_size: Batch size for SDF queries
    
    Returns:
        Trimesh mesh object, or None if extraction fails
    """
    try:
        from skimage import measure
        import trimesh
    except ImportError:
        print("Please install scikit-image and trimesh: pip install scikit-image trimesh")
        return None
    
    # Create grid
    grid = create_grid(resolution, bounds)
    
    # Query SDF in batches
    sdf_values = []
    num_points = len(grid)
    
    for i in range(0, num_points, batch_size):
        batch = grid[i:i+batch_size]
        batch_tensor = torch.from_numpy(batch).unsqueeze(0).to(device)
        
        with torch.no_grad():
            sdf_batch = sdf_func(batch_tensor)
        
        sdf_values.append(sdf_batch.cpu().numpy().squeeze())
    
    sdf_values = np.concatenate(sdf_values)
    sdf_volume = sdf_values.reshape(resolution, resolution, resolution)
    
    # Run marching cubes
    try:
        verts, faces, normals, _ = measure.marching_cubes(
            sdf_volume,
            level=level,
            spacing=((bounds[1] - bounds[0]) / resolution,) * 3
        )
        
        # Adjust vertices to correct coordinates
        verts = verts + bounds[0]
        
        # Create mesh
        mesh = trimesh.Trimesh(
            vertices=verts,
            faces=faces,
            vertex_normals=normals
        )
        
        return mesh
    
    except Exception as e:
        print(f"Marching cubes failed: {e}")
        return None


def save_mesh(mesh, filepath: str):
    """Save mesh to file (PLY, OBJ, STL, etc.)."""
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    
    mesh.export(str(filepath))
    print(f"Saved mesh to {filepath}")


def load_mesh(filepath: str):
    """Load mesh from file."""
    try:
        import trimesh
        return trimesh.load(filepath)
    except ImportError:
        print("Please install trimesh: pip install trimesh")
        return None


def mesh_to_point_cloud(
    mesh,
    num_points: int = 10000,
    sample_surface: bool = True
) -> np.ndarray:
    """
    Sample point cloud from mesh.
    
    Args:
        mesh: Trimesh mesh object
        num_points: Number of points to sample
        sample_surface: If True, sample uniformly on surface
    
    Returns:
        (num_points, 3) point cloud
    """
    if sample_surface:
        points, _ = mesh.sample(num_points, return_index=True)
    else:
        points = mesh.vertices
        if len(points) > num_points:
            idx = np.random.choice(len(points), num_points, replace=False)
            points = points[idx]
    
    return points.astype(np.float32)


def point_cloud_to_sdf_samples(
    points: np.ndarray,
    num_surface: int = 100000,
    num_uniform: int = 50000,
    noise_std: float = 0.005
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate SDF training samples from point cloud.
    
    Args:
        points: (N, 3) surface points
        num_surface: Number of near-surface samples
        num_uniform: Number of uniform samples
        noise_std: Noise to add to surface points
    
    Returns:
        query_points: (M, 3) query coordinates
        sdf_values: (M,) approximate SDF values
    """
    # Near-surface samples
    idx = np.random.choice(len(points), num_surface, replace=True)
    surface_samples = points[idx]
    surface_samples += np.random.randn(*surface_samples.shape) * noise_std
    
    # Uniform samples
    bounds = points.max(axis=0) - points.min(axis=0)
    center = (points.max(axis=0) + points.min(axis=0)) / 2
    uniform_samples = (np.random.rand(num_uniform, 3) - 0.5) * bounds * 1.5 + center
    
    # Combine
    query_points = np.vstack([surface_samples, uniform_samples])
    
    # Approximate SDF (distance to nearest point)
    # Note: This is an approximation; true SDF requires signed distance
    from scipy.spatial import cKDTree
    tree = cKDTree(points)
    distances, _ = tree.query(query_points)
    
    # For surface samples, SDF should be ~0 with small noise
    # For uniform samples, use unsigned distance (sign needs ray casting)
    sdf_values = distances
    sdf_values[:num_surface] *= np.random.choice([-1, 1], num_surface)
    
    return query_points.astype(np.float32), sdf_values.astype(np.float32)


def normalize_mesh(mesh, scale: float = 1.0):
    """
    Normalize mesh to fit in [-scale, scale]^3.
    
    Returns new mesh, doesn't modify original.
    """
    vertices = mesh.vertices.copy()
    
    # Center
    center = (vertices.max(axis=0) + vertices.min(axis=0)) / 2
    vertices -= center
    
    # Scale
    max_extent = np.abs(vertices).max()
    vertices = vertices / max_extent * scale
    
    import trimesh
    return trimesh.Trimesh(
        vertices=vertices,
        faces=mesh.faces.copy()
    )
