"""
PointNet Encoder

Baseline point cloud encoder trained from scratch.
Used for ablation comparison against Point-MAE.

Reference: PointNet: Deep Learning on Point Sets (CVPR 2017)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

from ..base_encoder import BasePointCloudEncoder
from ..registry import register_encoder


class TNet(nn.Module):
    """
    Transformation network for spatial transformer.
    
    Learns a transformation matrix to align point cloud.
    """
    
    def __init__(self, k: int = 3):
        """
        Args:
            k: Dimension of transformation (3 for input, 64 for features)
        """
        super().__init__()
        self.k = k
        
        self.conv1 = nn.Conv1d(k, 64, 1)
        self.conv2 = nn.Conv1d(64, 128, 1)
        self.conv3 = nn.Conv1d(128, 1024, 1)
        
        self.fc1 = nn.Linear(1024, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, k * k)
        
        self.bn1 = nn.BatchNorm1d(64)
        self.bn2 = nn.BatchNorm1d(128)
        self.bn3 = nn.BatchNorm1d(1024)
        self.bn4 = nn.BatchNorm1d(512)
        self.bn5 = nn.BatchNorm1d(256)
        
        # Initialize to identity
        self.fc3.weight.data.zero_()
        self.fc3.bias.data.copy_(torch.eye(k).view(-1))
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, k, N) input features
        
        Returns:
            (B, k, k) transformation matrix
        """
        B = x.shape[0]
        
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        
        x = F.max_pool1d(x, x.shape[2]).squeeze(2)
        
        x = F.relu(self.bn4(self.fc1(x)))
        x = F.relu(self.bn5(self.fc2(x)))
        x = self.fc3(x)
        
        x = x.view(B, self.k, self.k)
        return x


@register_encoder("pointnet")
class PointNetEncoder(BasePointCloudEncoder):
    """
    PointNet encoder for point cloud conditioning.
    
    This is the baseline used in the original Diffusion-SDF paper.
    Trained from scratch on the target dataset.
    """
    
    def __init__(
        self,
        output_dim: int = 1024,
        use_tnet: bool = True,
        use_feature_tnet: bool = False,
        freeze: bool = False,
        return_local_features: bool = False,
        **kwargs
    ):
        """
        Initialize PointNet encoder.
        
        Args:
            output_dim: Output feature dimension
            use_tnet: Use input transformation network
            use_feature_tnet: Use feature transformation network
            freeze: Freeze encoder (usually False for PointNet)
            return_local_features: If True, concatenate local and global features
        """
        super().__init__(freeze=freeze)
        
        self._output_dim = output_dim
        self.use_tnet = use_tnet
        self.use_feature_tnet = use_feature_tnet
        self.return_local_features = return_local_features
        
        # Input transformation
        if use_tnet:
            self.tnet_input = TNet(k=3)
        
        # MLP 1: (3) -> (64) -> (64)
        self.conv1 = nn.Conv1d(3, 64, 1)
        self.conv2 = nn.Conv1d(64, 64, 1)
        self.bn1 = nn.BatchNorm1d(64)
        self.bn2 = nn.BatchNorm1d(64)
        
        # Feature transformation
        if use_feature_tnet:
            self.tnet_feature = TNet(k=64)
        
        # MLP 2: (64) -> (64) -> (128) -> (output_dim)
        self.conv3 = nn.Conv1d(64, 64, 1)
        self.conv4 = nn.Conv1d(64, 128, 1)
        self.conv5 = nn.Conv1d(128, output_dim, 1)
        self.bn3 = nn.BatchNorm1d(64)
        self.bn4 = nn.BatchNorm1d(128)
        self.bn5 = nn.BatchNorm1d(output_dim)
        
        if freeze:
            self.freeze_parameters()
    
    @property
    def output_dim(self) -> int:
        return self._output_dim
    
    def encode(self, points: torch.Tensor) -> torch.Tensor:
        """
        Encode point cloud to global feature.
        
        Args:
            points: (B, N, 3) input point cloud
        
        Returns:
            (B, output_dim) global feature vector
            or (B, N, output_dim + 64) if return_local_features=True
        """
        B, N, _ = points.shape
        
        # Transpose for conv1d: (B, N, 3) -> (B, 3, N)
        x = points.transpose(1, 2)
        
        # Input transformation
        if self.use_tnet:
            trans_input = self.tnet_input(x)
            x = torch.bmm(trans_input, x)
        
        # MLP 1
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        
        # Feature transformation
        if self.use_feature_tnet:
            trans_feat = self.tnet_feature(x)
            x = torch.bmm(trans_feat, x)
        
        local_features = x  # Save for later if needed
        
        # MLP 2
        x = F.relu(self.bn3(self.conv3(x)))
        x = F.relu(self.bn4(self.conv4(x)))
        x = self.bn5(self.conv5(x))
        
        # Global max pooling
        global_features = F.max_pool1d(x, N).squeeze(2)  # (B, output_dim)
        
        if self.return_local_features:
            # Expand and concatenate for segmentation-style output
            global_expand = global_features.unsqueeze(2).expand(-1, -1, N)
            combined = torch.cat([local_features, global_expand], dim=1)
            return combined.transpose(1, 2)  # (B, N, output_dim + 64)
        
        return global_features


@register_encoder("pointnet_tokens")
class PointNetTokenEncoder(BasePointCloudEncoder):
    """
    PointNet encoder that outputs tokens for cross-attention.
    
    Groups points into clusters and encodes each cluster separately,
    producing a sequence of tokens compatible with transformer conditioning.
    """
    
    def __init__(
        self,
        num_tokens: int = 64,
        token_dim: int = 384,
        freeze: bool = False,
        **kwargs
    ):
        """
        Args:
            num_tokens: Number of output tokens
            token_dim: Dimension of each token
            freeze: Freeze encoder weights
        """
        super().__init__(freeze=freeze)
        
        self.num_tokens = num_tokens
        self._output_dim = token_dim
        
        # Shared MLP for point features
        self.mlp1 = nn.Sequential(
            nn.Conv1d(3, 64, 1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Conv1d(64, 128, 1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Conv1d(128, 256, 1),
            nn.BatchNorm1d(256),
            nn.ReLU()
        )
        
        # Token projection
        self.token_proj = nn.Sequential(
            nn.Conv1d(256, token_dim, 1),
            nn.BatchNorm1d(token_dim)
        )
        
        # Learnable token queries
        self.token_queries = nn.Parameter(torch.randn(1, num_tokens, token_dim))
        
        # Cross-attention for token extraction
        self.cross_attn = nn.MultiheadAttention(
            token_dim, num_heads=4, batch_first=True
        )
        
        if freeze:
            self.freeze_parameters()
    
    @property
    def output_dim(self) -> int:
        return self._output_dim
    
    def encode(self, points: torch.Tensor) -> torch.Tensor:
        """
        Encode point cloud to token sequence.
        
        Args:
            points: (B, N, 3) input point cloud
        
        Returns:
            (B, num_tokens, token_dim) token features for cross-attention
        """
        B = points.shape[0]
        
        # Point features
        x = points.transpose(1, 2)  # (B, 3, N)
        x = self.mlp1(x)  # (B, 256, N)
        x = self.token_proj(x)  # (B, token_dim, N)
        x = x.transpose(1, 2)  # (B, N, token_dim)
        
        # Use cross-attention to extract tokens
        queries = self.token_queries.expand(B, -1, -1)  # (B, num_tokens, token_dim)
        tokens, _ = self.cross_attn(queries, x, x)
        
        return tokens  # (B, num_tokens, token_dim)
