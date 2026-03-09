"""
SDF Decoder MLP

Given a query point and latent features, predicts the signed distance value.

This is the core network that represents 3D shapes as SDFs.
Uses features interpolated from tri-planes plus positional encoding.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, List
import math


class PositionalEncoding(nn.Module):
    """
    Positional encoding for query coordinates.
    
    Maps 3D coordinates to higher-dimensional features using
    sinusoidal functions at multiple frequencies.
    """
    
    def __init__(
        self,
        input_dim: int = 3,
        num_frequencies: int = 6,
        include_input: bool = True
    ):
        """
        Args:
            input_dim: Input dimension (3 for xyz)
            num_frequencies: Number of frequency bands
            include_input: Include original coordinates
        """
        super().__init__()
        
        self.input_dim = input_dim
        self.num_frequencies = num_frequencies
        self.include_input = include_input
        
        # Compute output dimension
        self.output_dim = input_dim * num_frequencies * 2
        if include_input:
            self.output_dim += input_dim
        
        # Frequency bands
        freq_bands = 2.0 ** torch.linspace(0, num_frequencies - 1, num_frequencies)
        self.register_buffer('freq_bands', freq_bands)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply positional encoding.
        
        Args:
            x: (B, N, 3) coordinates
        
        Returns:
            (B, N, output_dim) encoded coordinates
        """
        encoded = []
        
        if self.include_input:
            encoded.append(x)
        
        for freq in self.freq_bands:
            encoded.append(torch.sin(freq * x * math.pi))
            encoded.append(torch.cos(freq * x * math.pi))
        
        return torch.cat(encoded, dim=-1)


class SDFDecoder(nn.Module):
    """
    SDF Decoder MLP.
    
    Takes query points and latent features, outputs signed distance values.
    
    Architecture: 9-layer MLP with skip connections
    - Input: positional encoding of xyz + latent features
    - Hidden: 512 dimensions
    - Output: signed distance value
    """
    
    def __init__(
        self,
        latent_dim: int = 768,
        hidden_dim: int = 512,
        num_layers: int = 9,
        skip_connections: List[int] = [4],
        use_positional_encoding: bool = True,
        num_frequencies: int = 6,
        output_dim: int = 1
    ):
        """
        Args:
            latent_dim: Dimension of latent features (from tri-plane interpolation)
            hidden_dim: Hidden layer dimension
            num_layers: Number of MLP layers
            skip_connections: Layer indices for skip connections
            use_positional_encoding: Use positional encoding for xyz
            num_frequencies: Frequencies for positional encoding
            output_dim: Output dimension (1 for SDF value)
        """
        super().__init__()
        
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.skip_connections = skip_connections
        
        # Positional encoding
        self.use_positional_encoding = use_positional_encoding
        if use_positional_encoding:
            self.pos_encoder = PositionalEncoding(
                input_dim=3,
                num_frequencies=num_frequencies
            )
            coord_dim = self.pos_encoder.output_dim
        else:
            coord_dim = 3
        
        # Input dimension: positional encoded xyz + latent features
        input_dim = coord_dim + latent_dim
        
        # Build MLP layers
        self.layers = nn.ModuleList()
        
        for i in range(num_layers):
            if i == 0:
                layer_in = input_dim
            elif i in skip_connections:
                layer_in = hidden_dim + input_dim  # Skip connection
            else:
                layer_in = hidden_dim
            
            if i == num_layers - 1:
                layer_out = output_dim
            else:
                layer_out = hidden_dim
            
            self.layers.append(nn.Linear(layer_in, layer_out))
        
        # Weight initialization
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights for SDF prediction."""
        for i, layer in enumerate(self.layers):
            if i < len(self.layers) - 1:
                # Hidden layers: standard init
                nn.init.kaiming_normal_(layer.weight, nonlinearity='relu')
                nn.init.zeros_(layer.bias)
            else:
                # Output layer: small weights for stable initial predictions
                nn.init.normal_(layer.weight, std=0.0001)
                nn.init.zeros_(layer.bias)
    
    def forward(
        self,
        query_points: torch.Tensor,
        latent_features: torch.Tensor
    ) -> torch.Tensor:
        """
        Predict SDF values at query points.
        
        Args:
            query_points: (B, N, 3) query coordinates in [-1, 1]
            latent_features: (B, N, latent_dim) features from tri-plane interpolation
        
        Returns:
            (B, N, 1) predicted signed distance values
        """
        # Positional encoding
        if self.use_positional_encoding:
            coords = self.pos_encoder(query_points)
        else:
            coords = query_points
        
        # Concatenate coordinates and latent features
        x = torch.cat([coords, latent_features], dim=-1)
        input_features = x
        
        # MLP forward
        for i, layer in enumerate(self.layers):
            if i in self.skip_connections:
                x = torch.cat([x, input_features], dim=-1)
            
            x = layer(x)
            
            # Activation (except last layer)
            if i < len(self.layers) - 1:
                x = F.relu(x)
        
        return x
    
    def forward_with_gradient(
        self,
        query_points: torch.Tensor,
        latent_features: torch.Tensor
    ) -> tuple:
        """
        Predict SDF and compute gradient (normal direction).
        
        Useful for visualization and regularization.
        
        Returns:
            sdf: (B, N, 1) SDF values
            gradient: (B, N, 3) gradient of SDF w.r.t. xyz
        """
        query_points.requires_grad_(True)
        
        sdf = self.forward(query_points, latent_features)
        
        # Compute gradient
        gradient = torch.autograd.grad(
            outputs=sdf,
            inputs=query_points,
            grad_outputs=torch.ones_like(sdf),
            create_graph=True,
            retain_graph=True
        )[0]
        
        return sdf, gradient


class SDFDecoderWithTriplane(nn.Module):
    """
    Combined module that handles tri-plane interpolation and SDF decoding.
    
    Convenience wrapper that takes query points and tri-plane features,
    interpolates features, and predicts SDF values.
    """
    
    def __init__(
        self,
        plane_features: int = 256,
        latent_dim: int = 768,  # plane_features * 3
        hidden_dim: int = 512,
        num_layers: int = 9,
        skip_connections: List[int] = [4]
    ):
        super().__init__()
        
        self.sdf_decoder = SDFDecoder(
            latent_dim=latent_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            skip_connections=skip_connections
        )
    
    def interpolate_features(
        self,
        planes: torch.Tensor,
        query_points: torch.Tensor
    ) -> torch.Tensor:
        """
        Interpolate features from tri-planes at query points.
        
        Args:
            planes: (B, C, H, W, 3) tri-plane features
            query_points: (B, N, 3) query coordinates
        
        Returns:
            (B, N, C*3) interpolated features
        """
        B, C, H, W, _ = planes.shape
        
        # Extract coordinate pairs for each plane
        xy = query_points[..., :2]
        xz = query_points[..., [0, 2]]
        yz = query_points[..., 1:]
        
        # Grid sample from each plane
        grids = [xy, xz, yz]
        features = []
        
        for i, grid in enumerate(grids):
            # Reshape grid for grid_sample: (B, N, 2) -> (B, 1, N, 2)
            grid = grid.unsqueeze(1)
            
            # Sample: (B, C, H, W) -> (B, C, 1, N)
            feat = F.grid_sample(
                planes[..., i],
                grid,
                align_corners=True,
                mode='bilinear',
                padding_mode='border'
            )
            
            # Reshape: (B, C, 1, N) -> (B, N, C)
            feat = feat.squeeze(2).transpose(1, 2)
            features.append(feat)
        
        # Concatenate: (B, N, C*3)
        return torch.cat(features, dim=-1)
    
    def forward(
        self,
        query_points: torch.Tensor,
        planes: torch.Tensor
    ) -> torch.Tensor:
        """
        Predict SDF values at query points using tri-plane features.
        
        Args:
            query_points: (B, N, 3) query coordinates
            planes: (B, C, H, W, 3) tri-plane features
        
        Returns:
            (B, N, 1) SDF values
        """
        # Interpolate features
        latent_features = self.interpolate_features(planes, query_points)
        
        # Predict SDF
        sdf = self.sdf_decoder(query_points, latent_features)
        
        return sdf
