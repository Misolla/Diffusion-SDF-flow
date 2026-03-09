"""
Evaluation Metrics

Implements metrics for evaluating generative model quality:
- MMD (Minimum Matching Distance): Quality
- COV (Coverage): Diversity
- 1-NNA (1-Nearest Neighbor Accuracy): Fidelity
- TMD (Total Mutual Difference): Multi-modal diversity
- CONS (Consistency): Conditioning consistency
"""

import torch
import numpy as np
from typing import List, Tuple, Optional
from scipy.spatial.distance import cdist
from sklearn.neighbors import NearestNeighbors


def compute_chamfer_distance(pc1: np.ndarray, pc2: np.ndarray) -> float:
    """Compute Chamfer Distance between two point clouds."""
    from .chamfer import chamfer_distance
    return chamfer_distance(pc1, pc2)


def compute_mmd(
    generated_pcs: List[np.ndarray],
    reference_pcs: List[np.ndarray],
    use_emd: bool = False
) -> float:
    """
    Compute Minimum Matching Distance (MMD).
    
    For each reference, find the closest generated sample.
    MMD = (1/|R|) Σ min_{g∈G} d(r, g)
    
    Lower is better. Measures generation quality.
    
    Args:
        generated_pcs: List of generated point clouds
        reference_pcs: List of reference point clouds
        use_emd: Use EMD instead of Chamfer Distance
    
    Returns:
        MMD score
    """
    num_gen = len(generated_pcs)
    num_ref = len(reference_pcs)
    
    # Compute all pairwise distances
    distances = np.zeros((num_ref, num_gen))
    
    for i, ref in enumerate(reference_pcs):
        for j, gen in enumerate(generated_pcs):
            if use_emd:
                from .chamfer import earth_mover_distance
                distances[i, j] = earth_mover_distance(ref, gen)
            else:
                distances[i, j] = compute_chamfer_distance(ref, gen)
    
    # For each reference, find minimum distance to any generated
    min_distances = distances.min(axis=1)
    
    return min_distances.mean()


def compute_coverage(
    generated_pcs: List[np.ndarray],
    reference_pcs: List[np.ndarray],
    threshold: Optional[float] = None
) -> float:
    """
    Compute Coverage (COV).
    
    Fraction of reference samples that have a close generated sample.
    COV = (1/|R|) Σ 1[min_{g∈G} d(r, g) < threshold]
    
    Higher is better. Measures diversity.
    
    Args:
        generated_pcs: List of generated point clouds
        reference_pcs: List of reference point clouds
        threshold: Distance threshold (auto-computed if None)
    
    Returns:
        Coverage score in [0, 1]
    """
    num_gen = len(generated_pcs)
    num_ref = len(reference_pcs)
    
    # Compute all pairwise distances
    distances = np.zeros((num_ref, num_gen))
    
    for i, ref in enumerate(reference_pcs):
        for j, gen in enumerate(generated_pcs):
            distances[i, j] = compute_chamfer_distance(ref, gen)
    
    # Auto threshold: median of reference-to-reference distances
    if threshold is None:
        ref_ref_dists = []
        for i in range(min(50, num_ref)):
            for j in range(i + 1, min(50, num_ref)):
                ref_ref_dists.append(
                    compute_chamfer_distance(reference_pcs[i], reference_pcs[j])
                )
        threshold = np.median(ref_ref_dists)
    
    # Count covered references
    min_distances = distances.min(axis=1)
    covered = (min_distances < threshold).sum()
    
    return covered / num_ref


def compute_1nna(
    generated_pcs: List[np.ndarray],
    reference_pcs: List[np.ndarray]
) -> float:
    """
    Compute 1-Nearest Neighbor Accuracy (1-NNA).
    
    Train a 1-NN classifier to distinguish generated from reference.
    If generated ≈ reference, accuracy should be ~50%.
    
    1-NNA = (# gen with gen-NN + # ref with ref-NN) / (|G| + |R|)
    
    Closer to 50% is better.
    
    Args:
        generated_pcs: List of generated point clouds
        reference_pcs: List of reference point clouds
    
    Returns:
        1-NNA score (50% = perfect)
    """
    num_gen = len(generated_pcs)
    num_ref = len(reference_pcs)
    
    # Combine all samples
    all_pcs = generated_pcs + reference_pcs
    labels = [0] * num_gen + [1] * num_ref  # 0 = generated, 1 = reference
    
    num_total = len(all_pcs)
    
    # Compute all pairwise distances
    distances = np.zeros((num_total, num_total))
    
    for i in range(num_total):
        for j in range(i + 1, num_total):
            d = compute_chamfer_distance(all_pcs[i], all_pcs[j])
            distances[i, j] = d
            distances[j, i] = d
    
    # Set diagonal to infinity
    np.fill_diagonal(distances, np.inf)
    
    # Find nearest neighbor for each sample
    nn_indices = distances.argmin(axis=1)
    
    # Count correct classifications
    correct = 0
    for i, nn_idx in enumerate(nn_indices):
        if labels[i] == labels[nn_idx]:
            correct += 1
    
    return correct / num_total


def compute_tmd(
    completions: List[List[np.ndarray]]
) -> float:
    """
    Compute Total Mutual Difference (TMD).
    
    Measures diversity of multiple completions for the same input.
    TMD = average pairwise distance between completions.
    
    Higher is better (more diverse).
    
    Args:
        completions: List of lists, where each inner list contains
                    multiple completions for one input
    
    Returns:
        TMD score
    """
    all_tmds = []
    
    for completion_set in completions:
        n = len(completion_set)
        if n < 2:
            continue
        
        # Compute pairwise distances
        pairwise_dists = []
        for i in range(n):
            for j in range(i + 1, n):
                d = compute_chamfer_distance(
                    completion_set[i], completion_set[j]
                )
                pairwise_dists.append(d)
        
        all_tmds.append(np.mean(pairwise_dists))
    
    return np.mean(all_tmds) if all_tmds else 0.0


def compute_cons(
    partial_pcs: List[np.ndarray],
    completed_pcs: List[np.ndarray],
    sdf_func=None
) -> float:
    """
    Compute Consistency (CONS).
    
    Measures how well completions contain the conditioning input.
    CONS = average |SDF(p)| for points p in partial input.
    
    Lower is better (generated shape contains input points).
    
    Args:
        partial_pcs: List of partial point clouds (conditioning)
        completed_pcs: List of completed shapes (as point clouds)
        sdf_func: Optional SDF function to query
    
    Returns:
        CONS score
    """
    if sdf_func is not None:
        # Use SDF to measure consistency
        all_cons = []
        
        for partial, completed in zip(partial_pcs, completed_pcs):
            # Query SDF at partial points
            partial_tensor = torch.from_numpy(partial).unsqueeze(0).float()
            if torch.cuda.is_available():
                partial_tensor = partial_tensor.cuda()
            
            with torch.no_grad():
                sdf_values = sdf_func(partial_tensor)
            
            cons = sdf_values.abs().mean().item()
            all_cons.append(cons)
        
        return np.mean(all_cons)
    
    else:
        # Use Chamfer distance as proxy
        # Measure how close partial points are to completed shape
        all_cons = []
        
        for partial, completed in zip(partial_pcs, completed_pcs):
            # Distance from partial to completed
            partial = torch.from_numpy(partial).float()
            completed = torch.from_numpy(completed).float()
            
            dist = torch.cdist(partial, completed, p=2)
            min_dists = dist.min(dim=1)[0]
            
            cons = min_dists.mean().item()
            all_cons.append(cons)
        
        return np.mean(all_cons)


def compute_all_metrics(
    generated_pcs: List[np.ndarray],
    reference_pcs: List[np.ndarray],
    partial_pcs: Optional[List[np.ndarray]] = None,
    completions_per_input: int = 1
) -> dict:
    """
    Compute all evaluation metrics.
    
    Args:
        generated_pcs: List of generated point clouds
        reference_pcs: List of reference point clouds
        partial_pcs: Optional partial point clouds (for conditional)
        completions_per_input: Number of completions per input (for TMD)
    
    Returns:
        Dictionary of metric scores
    """
    results = {}
    
    print("Computing MMD...")
    results['mmd'] = compute_mmd(generated_pcs, reference_pcs)
    
    print("Computing Coverage...")
    results['coverage'] = compute_coverage(generated_pcs, reference_pcs)
    
    print("Computing 1-NNA...")
    results['1nna'] = compute_1nna(generated_pcs, reference_pcs)
    
    # Conditional metrics
    if partial_pcs is not None:
        print("Computing CONS...")
        results['cons'] = compute_cons(partial_pcs, generated_pcs)
        
        if completions_per_input > 1:
            print("Computing TMD...")
            # Group completions
            completions = []
            for i in range(0, len(generated_pcs), completions_per_input):
                completions.append(generated_pcs[i:i+completions_per_input])
            results['tmd'] = compute_tmd(completions)
    
    return results
