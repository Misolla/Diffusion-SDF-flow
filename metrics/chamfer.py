"""
Chamfer Distance

Bidirectional distance between two point clouds.
Used for evaluating shape reconstruction and generation quality.
"""

import torch
import numpy as np
from typing import Union, Tuple


def chamfer_distance(
    pc1: Union[torch.Tensor, np.ndarray],
    pc2: Union[torch.Tensor, np.ndarray],
    return_components: bool = False
) -> Union[float, Tuple[float, float, float]]:
    """
    Compute Chamfer Distance between two point clouds.
    
    CD(X, Y) = (1/|X|) Σ min_{y∈Y} ||x-y||² + (1/|Y|) Σ min_{x∈X} ||y-x||²
    
    Args:
        pc1: (N, 3) first point cloud
        pc2: (M, 3) second point cloud
        return_components: If True, return (cd_total, cd_1_to_2, cd_2_to_1)
    
    Returns:
        Chamfer distance (scalar) or tuple of distances
    """
    # Convert to torch if needed
    if isinstance(pc1, np.ndarray):
        pc1 = torch.from_numpy(pc1).float()
    if isinstance(pc2, np.ndarray):
        pc2 = torch.from_numpy(pc2).float()
    
    # Ensure 2D
    if pc1.dim() == 3:
        pc1 = pc1.squeeze(0)
    if pc2.dim() == 3:
        pc2 = pc2.squeeze(0)
    
    # Compute pairwise distances
    # dist[i,j] = ||pc1[i] - pc2[j]||²
    dist = torch.cdist(pc1, pc2, p=2).pow(2)
    
    # Min distances from pc1 to pc2
    min_dist_1_to_2, _ = dist.min(dim=1)
    cd_1_to_2 = min_dist_1_to_2.mean().item()
    
    # Min distances from pc2 to pc1
    min_dist_2_to_1, _ = dist.min(dim=0)
    cd_2_to_1 = min_dist_2_to_1.mean().item()
    
    # Total Chamfer Distance
    cd_total = cd_1_to_2 + cd_2_to_1
    
    if return_components:
        return cd_total, cd_1_to_2, cd_2_to_1
    return cd_total


def chamfer_distance_batch(
    pc1: torch.Tensor,
    pc2: torch.Tensor
) -> torch.Tensor:
    """
    Batch Chamfer Distance.
    
    Args:
        pc1: (B, N, 3) batch of point clouds
        pc2: (B, M, 3) batch of point clouds
    
    Returns:
        (B,) Chamfer distances
    """
    # Pairwise distances: (B, N, M)
    dist = torch.cdist(pc1, pc2, p=2).pow(2)
    
    # Min distances
    cd_1_to_2 = dist.min(dim=2)[0].mean(dim=1)  # (B,)
    cd_2_to_1 = dist.min(dim=1)[0].mean(dim=1)  # (B,)
    
    return cd_1_to_2 + cd_2_to_1


def earth_mover_distance(
    pc1: torch.Tensor,
    pc2: torch.Tensor,
    return_assignment: bool = False
) -> Union[float, Tuple[float, torch.Tensor]]:
    """
    Earth Mover's Distance (EMD) between point clouds.
    
    Requires both point clouds to have the same number of points.
    Uses Hungarian algorithm for optimal assignment.
    
    Args:
        pc1: (N, 3) first point cloud
        pc2: (N, 3) second point cloud (same N as pc1)
        return_assignment: If True, also return optimal assignment
    
    Returns:
        EMD value, optionally with assignment indices
    """
    try:
        from scipy.optimize import linear_sum_assignment
    except ImportError:
        raise ImportError("scipy required for EMD computation")
    
    if isinstance(pc1, torch.Tensor):
        pc1 = pc1.cpu().numpy()
    if isinstance(pc2, torch.Tensor):
        pc2 = pc2.cpu().numpy()
    
    assert pc1.shape[0] == pc2.shape[0], \
        f"Point clouds must have same size: {pc1.shape[0]} vs {pc2.shape[0]}"
    
    # Cost matrix
    cost = np.linalg.norm(pc1[:, None, :] - pc2[None, :, :], axis=2)
    
    # Optimal assignment
    row_ind, col_ind = linear_sum_assignment(cost)
    
    # EMD
    emd = cost[row_ind, col_ind].mean()
    
    if return_assignment:
        return emd, col_ind
    return emd


def hausdorff_distance(
    pc1: Union[torch.Tensor, np.ndarray],
    pc2: Union[torch.Tensor, np.ndarray],
    directed: bool = False
) -> float:
    """
    Hausdorff Distance between point clouds.
    
    H(X, Y) = max(max_{x∈X} min_{y∈Y} ||x-y||, max_{y∈Y} min_{x∈X} ||y-x||)
    
    Args:
        pc1, pc2: Point clouds
        directed: If True, only compute one direction (X to Y)
    
    Returns:
        Hausdorff distance
    """
    if isinstance(pc1, np.ndarray):
        pc1 = torch.from_numpy(pc1).float()
    if isinstance(pc2, np.ndarray):
        pc2 = torch.from_numpy(pc2).float()
    
    if pc1.dim() == 3:
        pc1 = pc1.squeeze(0)
    if pc2.dim() == 3:
        pc2 = pc2.squeeze(0)
    
    dist = torch.cdist(pc1, pc2, p=2)
    
    # Max of min distances from pc1 to pc2
    h_1_to_2 = dist.min(dim=1)[0].max().item()
    
    if directed:
        return h_1_to_2
    
    # Max of min distances from pc2 to pc1
    h_2_to_1 = dist.min(dim=0)[0].max().item()
    
    return max(h_1_to_2, h_2_to_1)
