"""
Conditional Dataset Loader

Loads data for Stage 3 conditional training with partial observations.
Supports both partial point cloud and image conditioning.
"""

import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
from pathlib import Path
import json
from typing import Optional, Dict, List, Tuple
from PIL import Image


class ConditionalDataset(Dataset):
    """
    Dataset for conditional shape generation/completion.
    
    Each item contains:
    - Full point cloud (for SDF supervision)
    - Partial point cloud (for conditioning)
    - Optional: 2D image (for conditioning)
    - Query points and SDF values
    """
    
    def __init__(
        self,
        data_path: str,
        split_file: Optional[str] = None,
        split: str = "train",
        num_surface_samples: int = 16384,
        partial_pc_size: int = 512,
        full_pc_size: int = 2048,
        crop_ratio: float = 0.5,
        crop_type: str = "random",  # "random", "front", "back", "side"
        use_images: bool = False,
        image_path: Optional[str] = None,
        image_size: Tuple[int, int] = (224, 224),
        surface_ratio: float = 0.7,
        normalize: bool = True
    ):
        """
        Args:
            data_path: Path to SDF CSV files
            split_file: JSON file with splits
            split: train/val/test
            num_surface_samples: Number of query points
            partial_pc_size: Number of points in partial cloud
            full_pc_size: Number of points in full cloud
            crop_ratio: How much of the point cloud to remove
            crop_type: Method for creating partial view
            use_images: Load 2D images for conditioning
            image_path: Path to rendered images
            image_size: Size to resize images
            surface_ratio: Ratio of surface to grid samples
            normalize: Normalize coordinates
        """
        super().__init__()
        
        self.data_path = Path(data_path)
        self.num_surface_samples = num_surface_samples
        self.partial_pc_size = partial_pc_size
        self.full_pc_size = full_pc_size
        self.crop_ratio = crop_ratio
        self.crop_type = crop_type
        self.use_images = use_images
        self.image_path = Path(image_path) if image_path else None
        self.image_size = image_size
        self.surface_ratio = surface_ratio
        self.normalize = normalize
        
        # Load file list
        self.file_list = self._load_file_list(split_file, split)
    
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
            files = list(self.data_path.glob("*.csv"))
        
        files = [f for f in files if f.exists()]
        return files
    
    def _load_sdf_data(self, file_path: Path) -> Dict[str, np.ndarray]:
        """Load SDF data from CSV."""
        df = pd.read_csv(file_path, header=None)
        data = df.values.astype(np.float32)
        points = data[:, :3]
        sdf = data[:, 3]
        
        if self.normalize:
            center = (points.max(axis=0) + points.min(axis=0)) / 2
            scale = (points.max(axis=0) - points.min(axis=0)).max() / 2
            points = (points - center) / (scale + 1e-8)
        
        surface_mask = np.abs(sdf) < 0.1
        
        return {
            'points': points,
            'sdf': sdf,
            'surface_mask': surface_mask
        }
    
    def _create_partial_pc(
        self,
        points: np.ndarray,
        sdf: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Create partial point cloud by cropping.
        
        Returns:
            partial_pc: (partial_pc_size, 3) partial point cloud
            full_pc: (full_pc_size, 3) full point cloud
        """
        # Get surface points
        surface_idx = np.where(np.abs(sdf) < 0.02)[0]
        if len(surface_idx) < self.full_pc_size:
            surface_idx = np.where(np.abs(sdf) < 0.1)[0]
        
        # Sample full point cloud
        if len(surface_idx) >= self.full_pc_size:
            full_idx = np.random.choice(
                surface_idx, self.full_pc_size, replace=False
            )
        else:
            full_idx = np.random.choice(
                surface_idx, self.full_pc_size, replace=True
            )
        
        full_pc = points[full_idx]
        
        # Create partial by cropping
        if self.crop_type == "random":
            # Random plane crop
            axis = np.random.randint(3)
            direction = np.random.choice([-1, 1])
            threshold = np.percentile(
                full_pc[:, axis],
                (1 - self.crop_ratio) * 100 if direction > 0 else self.crop_ratio * 100
            )
            if direction > 0:
                mask = full_pc[:, axis] < threshold
            else:
                mask = full_pc[:, axis] > threshold
        
        elif self.crop_type == "front":
            # Keep front half (negative y)
            threshold = np.median(full_pc[:, 1])
            mask = full_pc[:, 1] < threshold
        
        elif self.crop_type == "back":
            # Keep back half (positive y)
            threshold = np.median(full_pc[:, 1])
            mask = full_pc[:, 1] > threshold
        
        elif self.crop_type == "side":
            # Keep one side (x axis)
            threshold = np.median(full_pc[:, 0])
            mask = full_pc[:, 0] < threshold
        
        else:
            mask = np.ones(len(full_pc), dtype=bool)
        
        partial_points = full_pc[mask]
        
        # Sample to target size
        if len(partial_points) >= self.partial_pc_size:
            idx = np.random.choice(
                len(partial_points), self.partial_pc_size, replace=False
            )
        else:
            idx = np.random.choice(
                len(partial_points), self.partial_pc_size, replace=True
            )
        
        partial_pc = partial_points[idx]
        
        return partial_pc, full_pc
    
    def _load_image(self, shape_name: str) -> Optional[torch.Tensor]:
        """Load rendered image for shape."""
        if self.image_path is None:
            return None
        
        # Try different image formats
        for ext in ['.png', '.jpg', '.jpeg']:
            img_file = self.image_path / f"{shape_name}{ext}"
            if img_file.exists():
                img = Image.open(img_file).convert('RGB')
                img = img.resize(self.image_size)
                img = np.array(img).astype(np.float32) / 255.0
                img = torch.from_numpy(img).permute(2, 0, 1)
                return img
        
        return None
    
    def _sample_query_points(
        self,
        data: Dict[str, np.ndarray]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Sample query points and SDF values."""
        points = data['points']
        sdf = data['sdf']
        surface_mask = data['surface_mask']
        
        num_surface = int(self.num_surface_samples * self.surface_ratio)
        num_grid = self.num_surface_samples - num_surface
        
        surface_idx = np.where(surface_mask)[0]
        
        if len(surface_idx) >= num_surface:
            surf_idx = np.random.choice(surface_idx, num_surface, replace=False)
        else:
            surf_idx = np.random.choice(surface_idx, num_surface, replace=True)
        
        grid_idx = np.random.choice(len(points), num_grid, replace=False)
        
        query_idx = np.concatenate([surf_idx, grid_idx])
        
        return points[query_idx], sdf[query_idx]
    
    def __len__(self) -> int:
        return len(self.file_list)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get one training sample.
        
        Returns:
            dict with:
            - 'full_pc': (full_pc_size, 3) complete point cloud
            - 'partial_pc': (partial_pc_size, 3) partial observation
            - 'query_points': (num_samples, 3) query coordinates
            - 'sdf': (num_samples,) SDF values
            - 'image': (3, H, W) optional rendered image
            - 'file_id': index
        """
        file_path = self.file_list[idx]
        shape_name = file_path.stem
        
        # Load SDF data
        data = self._load_sdf_data(file_path)
        
        # Create partial point cloud
        partial_pc, full_pc = self._create_partial_pc(
            data['points'], data['sdf']
        )
        
        # Sample query points
        query_points, sdf_values = self._sample_query_points(data)
        
        result = {
            'full_pc': torch.from_numpy(full_pc).float(),
            'partial_pc': torch.from_numpy(partial_pc).float(),
            'query_points': torch.from_numpy(query_points).float(),
            'sdf': torch.from_numpy(sdf_values).float(),
            'file_id': idx,
            'shape_name': shape_name
        }
        
        # Load image if available
        if self.use_images:
            image = self._load_image(shape_name)
            if image is not None:
                result['image'] = image
        
        return result


class ConditionalDataModule:
    """Data module for conditional training."""
    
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
        dataset = ConditionalDataset(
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
            pin_memory=True,
            collate_fn=self._collate_fn
        )
    
    def val_dataloader(self) -> DataLoader:
        dataset = ConditionalDataset(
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
            pin_memory=True,
            collate_fn=self._collate_fn
        )
    
    def _collate_fn(self, batch: List[Dict]) -> Dict[str, torch.Tensor]:
        """Custom collate function to handle optional image field."""
        result = {}
        
        # Stack all tensor fields
        for key in ['full_pc', 'partial_pc', 'query_points', 'sdf']:
            result[key] = torch.stack([b[key] for b in batch])
        
        result['file_id'] = [b['file_id'] for b in batch]
        result['shape_name'] = [b['shape_name'] for b in batch]
        
        # Handle optional image
        if 'image' in batch[0]:
            result['image'] = torch.stack([b['image'] for b in batch])
        
        return result
