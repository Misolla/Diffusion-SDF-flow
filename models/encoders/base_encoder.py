"""
Base Encoder Class

All encoders inherit from this to ensure a consistent interface,
making it easy to swap encoders in the pipeline.
"""

from abc import ABC, abstractmethod
from typing import Optional
import torch
import torch.nn as nn


class BaseEncoder(nn.Module, ABC):
    """
    Abstract base class for all encoders.
    
    All encoders (image and point cloud) must implement:
    - encode(): Convert input to feature tensor
    - output_dim: Property returning the output feature dimension
    
    This ensures any encoder can be dropped into the pipeline
    without changing the rest of the code.
    """
    
    def __init__(self, freeze: bool = False):
        """
        Args:
            freeze: If True, freeze all parameters (for pretrained models)
        """
        super().__init__()
        self._freeze = freeze
    
    @abstractmethod
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """
        Encode input to feature representation.
        
        Args:
            x: Input tensor
               - For images: (batch, channels, height, width)
               - For point clouds: (batch, num_points, 3)
        
        Returns:
            Feature tensor of shape:
            - (batch, num_tokens, feature_dim) for transformer-based
            - (batch, feature_dim) for global features
        """
        pass
    
    @property
    @abstractmethod
    def output_dim(self) -> int:
        """Return the output feature dimension."""
        pass
    
    def freeze_parameters(self):
        """Freeze all parameters in the encoder."""
        for param in self.parameters():
            param.requires_grad = False
    
    def unfreeze_parameters(self):
        """Unfreeze all parameters in the encoder."""
        for param in self.parameters():
            param.requires_grad = True
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass - calls encode()."""
        return self.encode(x)
    
    def get_num_parameters(self, trainable_only: bool = False) -> int:
        """Count number of parameters."""
        if trainable_only:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.parameters())


class BaseImageEncoder(BaseEncoder):
    """Base class for image encoders (DINOv3, ResNet, CLIP, etc.)."""
    
    @property
    @abstractmethod
    def input_size(self) -> tuple:
        """Expected input image size (height, width)."""
        pass
    
    @property
    def expects_normalized(self) -> bool:
        """Whether the encoder expects normalized inputs."""
        return True


class BasePointCloudEncoder(BaseEncoder):
    """Base class for point cloud encoders (Point-MAE, PointNet, etc.)."""
    
    @property
    def expected_num_points(self) -> Optional[int]:
        """Expected number of input points (None if flexible)."""
        return None
