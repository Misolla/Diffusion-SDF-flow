"""
SDF Dataset Loader

Loads SDF samples from CSV files for Stage 1 training.
Each CSV file contains query points and their SDF values for one shape.

Format: x, y, z, sdf_value (one sample per line)
"""

import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
from pathlib import Path
import json
from typing import Optional, Tuple, List, Dict
import random


class SDFDataset(Dataset):
    """
    Dataset for loading SDF samples.
    
    Each item corresponds to one 3D shape, containing:
    - Point cloud (surface points)
    - Query points (both surface and grid samples)
    - SDF values at query points
    """
    
    def __init__(
        self,
        data_path: str,
        split_file: Optional[str] = None,
        split: str = "train",
        num_surface_samples: int = 16384,
        num_grid_samples: int = 4096,
        surface_ratio: float = 0.7,
        point_cloud_size: int = 2048,
        normalize: bool = True,
        cache_data: bool = False
    ):
        """
        Args:
            data_path: Path to directory containing CSV files
            split_file: JSON file with train/val/test splits
            split: Which split to use ("train", "val", "test")
            num_surface_samples: Number of near-surface query samples
            num_grid_samples: Number of uniform grid query samples
            surface_ratio: Ratio of surface to grid samples per batch
            point_cloud_size: Number of points in point cloud
            normalize: Normalize coordinates to [-1, 1]
            cache_data: Cache all data in memory
        """
        super().__init__()
        
        self.data_path = Path(data_path)
        self.num_surface_samples = num_surface_samples
        self.num_grid_samples = num_grid_samples
        self.surface_ratio = surface_ratio
        self.point_cloud_size = point_cloud_size
        self.normalize = normalize
        self.cache_data = cache_data
        
        # Load file list
        self.file_list = self._load_file_list(split_file, split)
        
        # Cache if requested
        self.cache = {}
        if cache_data:
            self._cache_all_data()
    
    def _load_file_list(
        self,
        split_file: Optional[str],
        split: str
    ) -> List[Path]:
        """Load list of data files."""
        if split_file is not None and Path(split_file).exists():
            with open(split_file, 'r') as f:
                splits = json.load(f)
            file_names = splits.get(split, [])
            files = [self.data_path / name for name in file_names]
        else:
            # Use all CSV files in directory
            files = list(self.data_path.glob("*.csv"))
        
        # Filter existing files
        files = [f for f in files if f.exists()]
        
        if len(files) == 0:
            print(f"Warning: No files found in {self.data_path}")
        
        return files
    
    def _cache_all_data(self):
        """Cache all data in memory for faster access."""
        print(f"Caching {len(self.file_list)} files...")
        for i, file_path in enumerate(self.file_list):
            self.cache[i] = self._load_file(file_path)
            if (i + 1) % 100 == 0:
                print(f"  Cached {i + 1}/{len(self.file_list)}")
        print("Caching complete.")
    
    def _load_file(self, file_path: Path) -> Dict[str, np.ndarray]:
        """
        Load SDF data from CSV file.
        
        Returns dict with:
        - 'points': (N, 3) query coordinates
        - 'sdf': (N,) SDF values
        - 'surface_mask': (N,) boolean mask for near-surface points
        """
        df = pd.read_csv(file_path, header=None)
        
        # Assume format: x, y, z, sdf
        data = df.values.astype(np.float32)
        points = data[:, :3]
        sdf = data[:, 3]
        
        # Normalize to [-1, 1] if needed
        if self.normalize:
            center = (points.max(axis=0) + points.min(axis=0)) / 2
            scale = (points.max(axis=0) - points.min(axis=0)).max() / 2
            points = (points - center) / (scale + 1e-8)
        
        # Identify near-surface points (small SDF values)
        surface_mask = np.abs(sdf) < 0.1
        
        return {
            'points': points,
            'sdf': sdf,
            'surface_mask': surface_mask
        }
    
    def _sample_points(
        self,
        data: Dict[str, np.ndarray]
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Sample query points for training.
        
        Returns:
        - point_cloud: (point_cloud_size, 3) surface points
        - query_points: (num_queries, 3) query coordinates
        - sdf_values: (num_queries,) SDF values
        """
        points = data['points']
        sdf = data['sdf']
        surface_mask = data['surface_mask']
        
        # Sample point cloud from surface
        surface_idx = np.where(np.abs(sdf) < 0.02)[0]
        if len(surface_idx) < self.point_cloud_size:
            surface_idx = np.where(surface_mask)[0]
        
        if len(surface_idx) >= self.point_cloud_size:
            pc_idx = np.random.choice(
                surface_idx, self.point_cloud_size, replace=False
            )
        else:
            pc_idx = np.random.choice(
                surface_idx, self.point_cloud_size, replace=True
            )
        
        point_cloud = points[pc_idx]
        
        # Sample query points: mix of surface and grid
        num_surface = int(self.num_surface_samples * self.surface_ratio)
        num_grid = self.num_surface_samples - num_surface
        
        # Near-surface samples
        if len(surface_idx) >= num_surface:
            surf_query_idx = np.random.choice(
                surface_idx, num_surface, replace=False
            )
        else:
            surf_query_idx = np.random.choice(
                surface_idx, num_surface, replace=True
            )
        
        # Grid samples (uniform in [-1, 1]^3)
        grid_idx = np.random.choice(len(points), num_grid, replace=False)
        
        query_idx = np.concatenate([surf_query_idx, grid_idx])
        query_points = points[query_idx]
        sdf_values = sdf[query_idx]
        
        return point_cloud, query_points, sdf_values
    
    def __len__(self) -> int:
        return len(self.file_list)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get one training sample.
        
        Returns:
            dict with:
            - 'point_cloud': (N_pc, 3) surface point cloud
            - 'query_points': (N_query, 3) query coordinates
            - 'sdf': (N_query,) SDF values
            - 'file_id': index for identification
        """
        # Load data
        if self.cache_data and idx in self.cache:
            data = self.cache[idx]
        else:
            data = self._load_file(self.file_list[idx])
        
        # Sample points
        point_cloud, query_points, sdf_values = self._sample_points(data)
        
        return {
            'point_cloud': torch.from_numpy(point_cloud).float(),
            'query_points': torch.from_numpy(query_points).float(),
            'sdf': torch.from_numpy(sdf_values).float(),
            'file_id': idx
        }


class SDFDataModule:
    """
    Data module for SDF training.
    
    Provides train/val/test dataloaders.
    """
    
    def __init__(
        self,
        data_path: str,
        split_file: Optional[str] = None,
        batch_size: int = 32,
        num_workers: int = 4,
        **dataset_kwargs
    ):
        self.data_path = data_path
        self.split_file = split_file
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.dataset_kwargs = dataset_kwargs
    
    def train_dataloader(self) -> DataLoader:
        dataset = SDFDataset(
            self.data_path,
            self.split_file,
            split="train",
            **self.dataset_kwargs
        )
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True
        )
    
    def val_dataloader(self) -> DataLoader:
        dataset = SDFDataset(
            self.data_path,
            self.split_file,
            split="val",
            **self.dataset_kwargs
        )
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True
        )
    
    def test_dataloader(self) -> DataLoader:
        dataset = SDFDataset(
            self.data_path,
            self.split_file,
            split="test",
            **self.dataset_kwargs
        )
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True
        )
