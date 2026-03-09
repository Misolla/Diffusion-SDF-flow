"""
PointNet with Tri-Plane Projection

Encodes point clouds by projecting features onto three orthogonal planes
(XY, XZ, YZ), capturing spatial structure while being memory efficient.

This is used in Stage 1 for encoding the full point cloud representation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional


class ResNetBlock(nn.Module):
    """ResNet-style block for processing point features."""
    
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, 1)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.conv2 = nn.Conv1d(out_channels, out_channels, 1)
        self.bn2 = nn.BatchNorm1d(out_channels)
        
        # Shortcut if dimensions change
        self.shortcut = nn.Identity()
        if in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, 1),
                nn.BatchNorm1d(out_channels)
            )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.shortcut(x)
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        return F.relu(x + residual)


class PlaneProjection(nn.Module):
    """
    Project 3D point features onto a 2D plane.
    
    For each point, accumulates features at the corresponding 2D location.
    """
    
    def __init__(
        self,
        feature_dim: int,
        plane_resolution: int = 64,
        aggregation: str = "mean"
    ):
        """
        Args:
            feature_dim: Dimension of point features
            plane_resolution: Resolution of output plane (H = W = resolution)
            aggregation: How to aggregate features at same location ("mean", "max", "sum")
        """
        super().__init__()
        self.feature_dim = feature_dim
        self.resolution = plane_resolution
        self.aggregation = aggregation
    
    def forward(
        self,
        features: torch.Tensor,
        coords_2d: torch.Tensor
    ) -> torch.Tensor:
        """
        Project features onto plane.
        
        Args:
            features: (B, C, N) point features
            coords_2d: (B, N, 2) 2D coordinates in [-1, 1]
        
        Returns:
            (B, C, H, W) plane features
        """
        B, C, N = features.shape
        H = W = self.resolution
        device = features.device
        
        # Initialize output plane
        plane = torch.zeros(B, C, H, W, device=device)
        count = torch.zeros(B, 1, H, W, device=device)
        
        # Convert coordinates to pixel indices
        # coords_2d is in [-1, 1], map to [0, resolution-1]
        pixel_coords = ((coords_2d + 1) / 2 * (self.resolution - 1)).long()
        pixel_coords = pixel_coords.clamp(0, self.resolution - 1)
        
        # Scatter features to plane
        for b in range(B):
            for n in range(N):
                i, j = pixel_coords[b, n, 0], pixel_coords[b, n, 1]
                plane[b, :, i, j] += features[b, :, n]
                count[b, 0, i, j] += 1
        
        # Aggregate
        if self.aggregation == "mean":
            count = count.clamp(min=1)
            plane = plane / count
        
        return plane


class PlaneProjectionFast(nn.Module):
    """
    Fast plane projection using scatter operations.
    
    More efficient than loop-based projection.
    """
    
    def __init__(
        self,
        feature_dim: int,
        plane_resolution: int = 64
    ):
        super().__init__()
        self.feature_dim = feature_dim
        self.resolution = plane_resolution
    
    def forward(
        self,
        features: torch.Tensor,
        coords_2d: torch.Tensor
    ) -> torch.Tensor:
        """
        Project features onto plane using grid_sample for interpolation.
        
        Args:
            features: (B, C, N) point features
            coords_2d: (B, N, 2) 2D coordinates in [-1, 1]
        
        Returns:
            (B, C, H, W) plane features
        """
        B, C, N = features.shape
        H = W = self.resolution
        device = features.device
        
        # Create empty plane
        plane = torch.zeros(B, C, H, W, device=device)
        
        # Convert to pixel indices
        px = ((coords_2d[..., 0] + 1) / 2 * (W - 1)).long().clamp(0, W - 1)
        py = ((coords_2d[..., 1] + 1) / 2 * (H - 1)).long().clamp(0, H - 1)
        
        # Flatten indices
        flat_idx = py * W + px  # (B, N)
        
        # Scatter add
        features_t = features.transpose(1, 2)  # (B, N, C)
        
        for b in range(B):
            plane_flat = plane[b].view(C, -1)  # (C, H*W)
            plane_flat.scatter_add_(
                1,
                flat_idx[b:b+1].expand(C, -1),
                features_t[b].t()
            )
        
        return plane


class PointNetTriplane(nn.Module):
    """
    PointNet encoder with tri-plane projection.
    
    Architecture:
    1. Process points with ResNet blocks
    2. Project features onto XY, XZ, YZ planes
    3. Apply UNet-style refinement on planes
    
    Output: Three feature planes π ∈ R^(256 × 64 × 64 × 3)
    """
    
    def __init__(
        self,
        input_dim: int = 3,
        hidden_dims: list = [64, 128, 256, 512],
        plane_resolution: int = 64,
        plane_features: int = 256,
        use_unet: bool = True
    ):
        """
        Args:
            input_dim: Input point dimension (3 for xyz)
            hidden_dims: Hidden dimensions for ResNet blocks
            plane_resolution: Resolution of output planes
            plane_features: Number of features per plane
            use_unet: Apply UNet refinement to planes
        """
        super().__init__()
        
        self.plane_resolution = plane_resolution
        self.plane_features = plane_features
        
        # Initial projection
        self.input_proj = nn.Sequential(
            nn.Conv1d(input_dim, hidden_dims[0], 1),
            nn.BatchNorm1d(hidden_dims[0]),
            nn.ReLU()
        )
        
        # ResNet blocks
        self.blocks = nn.ModuleList()
        in_dim = hidden_dims[0]
        for out_dim in hidden_dims[1:]:
            self.blocks.append(ResNetBlock(in_dim, out_dim))
            in_dim = out_dim
        
        # Final feature projection
        self.feature_proj = nn.Sequential(
            nn.Conv1d(hidden_dims[-1], plane_features, 1),
            nn.BatchNorm1d(plane_features)
        )
        
        # Plane projection modules (one per plane)
        self.plane_proj = PlaneProjectionFast(
            plane_features,
            plane_resolution
        )
        
        # Optional UNet refinement for each plane
        self.use_unet = use_unet
        if use_unet:
            self.unet = PlaneUNet(plane_features, plane_features)
    
    def forward(
        self,
        points: torch.Tensor,
        return_point_features: bool = False
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Encode point cloud to tri-plane features.
        
        Args:
            points: (B, N, 3) input point cloud in [-1, 1]
            return_point_features: Also return per-point features
        
        Returns:
            planes: (B, plane_features, H, W, 3) tri-plane features
            point_features: (B, N, plane_features) optional per-point features
        """
        B, N, _ = points.shape
        
        # Transpose for conv1d
        x = points.transpose(1, 2)  # (B, 3, N)
        
        # Initial projection
        x = self.input_proj(x)
        
        # ResNet blocks
        for block in self.blocks:
            x = block(x)
        
        # Feature projection
        features = self.feature_proj(x)  # (B, plane_features, N)
        
        # Extract coordinate pairs for each plane
        xy = points[..., :2]   # XY plane
        xz = points[..., [0, 2]]  # XZ plane
        yz = points[..., 1:]   # YZ plane
        
        # Project to planes
        plane_xy = self.plane_proj(features, xy)
        plane_xz = self.plane_proj(features, xz)
        plane_yz = self.plane_proj(features, yz)
        
        # Stack planes: (B, C, H, W, 3)
        planes = torch.stack([plane_xy, plane_xz, plane_yz], dim=-1)
        
        # Optional UNet refinement
        if self.use_unet:
            # Process each plane
            refined = []
            for i in range(3):
                plane = planes[..., i]
                plane = self.unet(plane)
                refined.append(plane)
            planes = torch.stack(refined, dim=-1)
        
        if return_point_features:
            return planes, features.transpose(1, 2)
        
        return planes, None


class PlaneUNet(nn.Module):
    """
    Simple UNet for refining plane features.
    
    Captures multi-scale context in the projected features.
    """
    
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        
        # Encoder
        self.enc1 = self._conv_block(in_channels, 128)
        self.enc2 = self._conv_block(128, 256)
        self.enc3 = self._conv_block(256, 512)
        
        # Decoder
        self.dec3 = self._conv_block(512, 256)
        self.dec2 = self._conv_block(256 + 256, 128)
        self.dec1 = self._conv_block(128 + 128, out_channels)
        
        self.pool = nn.MaxPool2d(2)
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
    
    def _conv_block(self, in_ch: int, out_ch: int) -> nn.Module:
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Encoder
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        
        # Decoder
        d3 = self.dec3(e3)
        d2 = self.dec2(torch.cat([self.up(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up(d2), e1], dim=1))
        
        return d1


def interpolate_plane_features(
    planes: torch.Tensor,
    query_points: torch.Tensor
) -> torch.Tensor:
    """
    Interpolate features from tri-planes at query points.
    
    Args:
        planes: (B, C, H, W, 3) tri-plane features
        query_points: (B, M, 3) query points in [-1, 1]
    
    Returns:
        (B, M, C * 3) interpolated features
    """
    B, C, H, W, _ = planes.shape
    M = query_points.shape[1]
    
    # Extract coordinate pairs
    xy = query_points[..., :2]   # (B, M, 2)
    xz = query_points[..., [0, 2]]
    yz = query_points[..., 1:]
    
    # Grid sample expects (B, C, H, W) and grid (B, H_out, W_out, 2)
    # We have M query points, reshape as (B, 1, M, 2)
    xy_grid = xy.unsqueeze(1)  # (B, 1, M, 2)
    xz_grid = xz.unsqueeze(1)
    yz_grid = yz.unsqueeze(1)
    
    # Sample from each plane
    feat_xy = F.grid_sample(
        planes[..., 0], xy_grid, align_corners=True, mode='bilinear'
    ).squeeze(2)  # (B, C, M)
    
    feat_xz = F.grid_sample(
        planes[..., 1], xz_grid, align_corners=True, mode='bilinear'
    ).squeeze(2)
    
    feat_yz = F.grid_sample(
        planes[..., 2], yz_grid, align_corners=True, mode='bilinear'
    ).squeeze(2)
    
    # Concatenate: (B, C * 3, M) -> (B, M, C * 3)
    features = torch.cat([feat_xy, feat_xz, feat_yz], dim=1)
    features = features.transpose(1, 2)
    
    return features
