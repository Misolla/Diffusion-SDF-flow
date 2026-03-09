"""
Point-MAE Encoder

Masked Autoencoder pretrained on ShapeNet for point cloud understanding.
Provides rich 3D geometric features for conditioning shape completion.

Reference: https://github.com/Pang-Yatian/Point-MAE
Paper: Masked Autoencoders for Point Cloud Self-supervised Learning (ECCV 2022)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple
import math

from ..base_encoder import BasePointCloudEncoder
from ..registry import register_encoder


class PointPatchEmbed(nn.Module):
    """
    Embed point cloud patches into tokens.
    
    Groups points into local patches and embeds each patch.
    """
    
    def __init__(
        self,
        num_groups: int = 64,
        group_size: int = 32,
        embed_dim: int = 384
    ):
        super().__init__()
        self.num_groups = num_groups
        self.group_size = group_size
        self.embed_dim = embed_dim
        
        # Mini-PointNet for embedding each patch
        self.first_conv = nn.Sequential(
            nn.Conv1d(3, 128, 1),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Conv1d(128, 256, 1)
        )
        self.second_conv = nn.Sequential(
            nn.Conv1d(512, 512, 1),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Conv1d(512, embed_dim, 1)
        )
    
    def fps(self, points: torch.Tensor, num_samples: int) -> torch.Tensor:
        """
        Farthest Point Sampling.
        
        Args:
            points: (B, N, 3) point cloud
            num_samples: Number of points to sample
        
        Returns:
            Indices of sampled points (B, num_samples)
        """
        B, N, _ = points.shape
        device = points.device
        
        centroids = torch.zeros(B, num_samples, dtype=torch.long, device=device)
        distance = torch.ones(B, N, device=device) * 1e10
        
        # Start with random point
        farthest = torch.randint(0, N, (B,), dtype=torch.long, device=device)
        
        for i in range(num_samples):
            centroids[:, i] = farthest
            centroid = points[torch.arange(B, device=device), farthest].unsqueeze(1)
            dist = torch.sum((points - centroid) ** 2, dim=-1)
            distance = torch.min(distance, dist)
            farthest = torch.argmax(distance, dim=-1)
        
        return centroids
    
    def knn(
        self,
        points: torch.Tensor,
        centroids: torch.Tensor,
        k: int
    ) -> torch.Tensor:
        """
        K-Nearest Neighbors.
        
        Args:
            points: (B, N, 3) all points
            centroids: (B, M, 3) centroid points
            k: Number of neighbors
        
        Returns:
            Indices of k nearest neighbors (B, M, k)
        """
        B, N, _ = points.shape
        M = centroids.shape[1]
        
        # Compute distances
        dist = torch.cdist(centroids, points)  # (B, M, N)
        
        # Get k nearest
        _, indices = torch.topk(dist, k, dim=-1, largest=False)
        
        return indices
    
    def forward(self, points: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Embed point cloud into patch tokens.
        
        Args:
            points: (B, N, 3) input point cloud
        
        Returns:
            tokens: (B, num_groups, embed_dim) patch embeddings
            centers: (B, num_groups, 3) patch center positions
        """
        B, N, _ = points.shape
        
        # Sample group centers via FPS
        center_idx = self.fps(points, self.num_groups)
        centers = torch.gather(
            points, 1,
            center_idx.unsqueeze(-1).expand(-1, -1, 3)
        )
        
        # Find k nearest neighbors for each center
        knn_idx = self.knn(points, centers, self.group_size)
        
        # Gather neighbor points
        neighbors = torch.gather(
            points.unsqueeze(1).expand(-1, self.num_groups, -1, -1),
            2,
            knn_idx.unsqueeze(-1).expand(-1, -1, -1, 3)
        )  # (B, num_groups, group_size, 3)
        
        # Normalize to local coordinates
        neighbors = neighbors - centers.unsqueeze(2)
        
        # Embed patches with mini-PointNet
        # Reshape for conv1d: (B * num_groups, 3, group_size)
        neighbors = neighbors.view(B * self.num_groups, self.group_size, 3)
        neighbors = neighbors.transpose(1, 2)
        
        # First conv
        features = self.first_conv(neighbors)  # (B*G, 256, group_size)
        
        # Max pool and expand
        global_feat = F.max_pool1d(features, self.group_size)  # (B*G, 256, 1)
        global_feat = global_feat.expand(-1, -1, self.group_size)
        
        # Concat and second conv
        features = torch.cat([features, global_feat], dim=1)  # (B*G, 512, group_size)
        features = self.second_conv(features)  # (B*G, embed_dim, group_size)
        
        # Max pool to get patch embedding
        tokens = F.max_pool1d(features, self.group_size).squeeze(-1)
        tokens = tokens.view(B, self.num_groups, self.embed_dim)
        
        return tokens, centers


class TransformerBlock(nn.Module):
    """Standard transformer block with pre-norm."""
    
    def __init__(
        self,
        dim: int,
        num_heads: int = 6,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(
            dim, num_heads, dropout=dropout, batch_first=True
        )
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(int(dim * mlp_ratio), dim),
            nn.Dropout(dropout)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), self.norm1(x), self.norm1(x))[0]
        x = x + self.mlp(self.norm2(x))
        return x


class PointMAETransformer(nn.Module):
    """
    Point-MAE Transformer encoder.
    
    Architecture follows the original Point-MAE paper.
    """
    
    def __init__(
        self,
        embed_dim: int = 384,
        depth: int = 12,
        num_heads: int = 6,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0
    ):
        super().__init__()
        
        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads, mlp_ratio, dropout)
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(embed_dim)
        
        # Position embedding (learnable)
        self.pos_embed = nn.Sequential(
            nn.Linear(3, 128),
            nn.GELU(),
            nn.Linear(128, embed_dim)
        )
    
    def forward(
        self,
        tokens: torch.Tensor,
        centers: torch.Tensor
    ) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            tokens: (B, num_patches, embed_dim) patch embeddings
            centers: (B, num_patches, 3) patch center positions
        
        Returns:
            (B, num_patches, embed_dim) encoded features
        """
        # Add positional embedding
        pos = self.pos_embed(centers)
        x = tokens + pos
        
        # Transformer blocks
        for block in self.blocks:
            x = block(x)
        
        x = self.norm(x)
        return x


@register_encoder("point_mae")
class PointMAEEncoder(BasePointCloudEncoder):
    """
    Point-MAE encoder for point cloud conditioning.
    
    Uses pretrained weights from Point-MAE for rich 3D understanding.
    Returns patch-level features for cross-attention conditioning.
    """
    
    def __init__(
        self,
        checkpoint: Optional[str] = None,
        freeze: bool = True,
        num_groups: int = 64,
        group_size: int = 32,
        embed_dim: int = 384,
        depth: int = 12,
        num_heads: int = 6,
        output_global: bool = False,
        **kwargs
    ):
        """
        Initialize Point-MAE encoder.
        
        Args:
            checkpoint: Path to pretrained weights (optional)
            freeze: Whether to freeze weights
            num_groups: Number of point patches
            group_size: Points per patch
            embed_dim: Embedding dimension
            depth: Number of transformer blocks
            num_heads: Attention heads
            output_global: If True, return global feature via mean pooling
        """
        super().__init__(freeze=freeze)
        
        self._output_dim = embed_dim
        self.output_global = output_global
        
        # Patch embedding
        self.patch_embed = PointPatchEmbed(
            num_groups=num_groups,
            group_size=group_size,
            embed_dim=embed_dim
        )
        
        # Transformer encoder
        self.transformer = PointMAETransformer(
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads
        )
        
        # Load pretrained weights if provided
        if checkpoint is not None:
            self.load_pretrained(checkpoint)
        
        # Freeze if requested
        if freeze:
            self.freeze_parameters()
    
    @property
    def output_dim(self) -> int:
        return self._output_dim
    
    def load_pretrained(self, checkpoint_path: str):
        """Load pretrained weights."""
        state_dict = torch.load(checkpoint_path, map_location="cpu")
        
        # Handle different checkpoint formats
        if "model" in state_dict:
            state_dict = state_dict["model"]
        if "state_dict" in state_dict:
            state_dict = state_dict["state_dict"]
        
        # Filter encoder weights only
        encoder_state = {}
        for k, v in state_dict.items():
            if k.startswith("encoder."):
                encoder_state[k.replace("encoder.", "")] = v
            elif not k.startswith("decoder."):
                encoder_state[k] = v
        
        # Load with strict=False to handle missing/extra keys
        self.load_state_dict(encoder_state, strict=False)
        print(f"Loaded Point-MAE weights from {checkpoint_path}")
    
    def encode(self, points: torch.Tensor) -> torch.Tensor:
        """
        Encode point cloud to features.
        
        Args:
            points: (B, N, 3) input point cloud
        
        Returns:
            If output_global=True: (B, embed_dim) global feature
            If output_global=False: (B, num_groups, embed_dim) patch features
        """
        # Patch embedding
        tokens, centers = self.patch_embed(points)
        
        # Transformer encoding
        with torch.set_grad_enabled(not self._freeze):
            features = self.transformer(tokens, centers)
        
        if self.output_global:
            # Global feature via mean pooling
            return features.mean(dim=1)  # (B, embed_dim)
        else:
            # Patch-level features for cross-attention
            return features  # (B, num_groups, embed_dim)
    
    def forward_with_centers(
        self,
        points: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass that also returns patch centers.
        
        Useful for visualization and debugging.
        """
        tokens, centers = self.patch_embed(points)
        
        with torch.set_grad_enabled(not self._freeze):
            features = self.transformer(tokens, centers)
        
        return features, centers
