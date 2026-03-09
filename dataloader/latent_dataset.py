"""
Latent Dataset Loader

Loads extracted latent vectors for Stage 2 Flow Matching training.
Each file contains a latent vector z extracted from Stage 1.
"""

import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from pathlib import Path
import json
from typing import Optional, List


class LatentDataset(Dataset):
    """
    Dataset for loading extracted latent vectors.
    
    Used in Stage 2 to train the Flow Matching model
    on the latent space learned in Stage 1.
    """
    
    def __init__(
        self,
        latent_path: str,
        split_file: Optional[str] = None,
        split: str = "train",
        filter_by_chamfer: bool = False,
        chamfer_threshold: float = 0.01
    ):
        """
        Args:
            latent_path: Directory containing latent .txt or .npy files
            split_file: JSON file with train/val/test splits
            split: Which split to use
            filter_by_chamfer: Filter out latents with high chamfer distance
            chamfer_threshold: Maximum chamfer distance to include
        """
        super().__init__()
        
        self.latent_path = Path(latent_path)
        self.filter_by_chamfer = filter_by_chamfer
        self.chamfer_threshold = chamfer_threshold
        
        # Load latent vectors
        self.latents = self._load_latents(split_file, split)
    
    def _load_latents(
        self,
        split_file: Optional[str],
        split: str
    ) -> torch.Tensor:
        """Load all latent vectors."""
        # Get file list
        if split_file is not None and Path(split_file).exists():
            with open(split_file, 'r') as f:
                splits = json.load(f)
            file_names = splits.get(split, [])
        else:
            # Load all files
            txt_files = list(self.latent_path.glob("*.txt"))
            npy_files = list(self.latent_path.glob("*.npy"))
            file_names = [f.stem for f in txt_files + npy_files]
        
        # Load latents
        latents = []
        chamfer_file = self.latent_path / "cd.csv"
        chamfer_scores = {}
        
        # Load chamfer scores if available
        if self.filter_by_chamfer and chamfer_file.exists():
            import pandas as pd
            df = pd.read_csv(chamfer_file)
            for _, row in df.iterrows():
                chamfer_scores[row['name']] = row['chamfer']
        
        for name in file_names:
            # Try different extensions
            txt_path = self.latent_path / f"{name}.txt"
            npy_path = self.latent_path / f"{name}.npy"
            
            if txt_path.exists():
                latent = np.loadtxt(txt_path)
            elif npy_path.exists():
                latent = np.load(npy_path)
            else:
                continue
            
            # Filter by chamfer distance
            if self.filter_by_chamfer and name in chamfer_scores:
                if chamfer_scores[name] > self.chamfer_threshold:
                    continue
            
            latents.append(latent)
        
        if len(latents) == 0:
            raise ValueError(f"No latents found in {self.latent_path}")
        
        latents = np.stack(latents, axis=0)
        return torch.from_numpy(latents).float()
    
    def __len__(self) -> int:
        return len(self.latents)
    
    def __getitem__(self, idx: int) -> dict:
        """
        Get one latent vector.
        
        Returns:
            dict with 'latent': (latent_dim,) tensor
        """
        return {
            'latent': self.latents[idx],
            'idx': idx
        }
    
    def get_statistics(self) -> dict:
        """Compute statistics of the latent space."""
        return {
            'mean': self.latents.mean(dim=0),
            'std': self.latents.std(dim=0),
            'min': self.latents.min(dim=0)[0],
            'max': self.latents.max(dim=0)[0]
        }


class LatentDataModule:
    """Data module for latent training."""
    
    def __init__(
        self,
        latent_path: str,
        split_file: Optional[str] = None,
        batch_size: int = 64,
        num_workers: int = 4,
        **dataset_kwargs
    ):
        self.latent_path = latent_path
        self.split_file = split_file
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.dataset_kwargs = dataset_kwargs
    
    def train_dataloader(self) -> DataLoader:
        dataset = LatentDataset(
            self.latent_path,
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
        dataset = LatentDataset(
            self.latent_path,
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
