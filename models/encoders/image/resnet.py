"""
ResNet-18 Image Encoder

Baseline image encoder using ImageNet-pretrained ResNet-18.
Used for ablation comparison against DINOv3.
"""

import torch
import torch.nn as nn
from typing import Tuple
import torchvision.models as models
import torchvision.transforms as transforms

from ..base_encoder import BaseImageEncoder
from ..registry import register_encoder


@register_encoder("resnet18")
class ResNet18Encoder(BaseImageEncoder):
    """
    ResNet-18 encoder for image conditioning.
    
    This is the baseline used in the original Diffusion-SDF paper.
    Pretrained on ImageNet classification.
    """
    
    def __init__(
        self,
        pretrained: bool = True,
        freeze: bool = True,
        output_layer: str = "layer4",
        **kwargs
    ):
        """
        Initialize ResNet-18 encoder.
        
        Args:
            pretrained: Use ImageNet pretrained weights
            freeze: Freeze encoder weights
            output_layer: Which layer to extract features from
                         Options: "layer1", "layer2", "layer3", "layer4", "avgpool"
        """
        super().__init__(freeze=freeze)
        
        self.output_layer = output_layer
        
        # Load pretrained ResNet-18
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        self.resnet = models.resnet18(weights=weights)
        
        # Remove final FC layer
        self.resnet.fc = nn.Identity()
        
        # Determine output dimension based on layer
        self._output_dims = {
            "layer1": 64,
            "layer2": 128,
            "layer3": 256,
            "layer4": 512,
            "avgpool": 512
        }
        self._output_dim = self._output_dims[output_layer]
        
        # Freeze if requested
        if freeze:
            self.freeze_parameters()
        
        # Standard ImageNet normalization
        self.normalize = transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
        
        self._input_size = (224, 224)
    
    @property
    def output_dim(self) -> int:
        return self._output_dim
    
    @property
    def input_size(self) -> Tuple[int, int]:
        return self._input_size
    
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """
        Encode images to features.
        
        Args:
            x: (B, 3, H, W) input images, normalized to [0, 1]
        
        Returns:
            If output_layer="avgpool": (B, 512) global features
            Otherwise: (B, C, H', W') spatial features
        """
        # Normalize with ImageNet stats
        x = self.normalize(x)
        
        with torch.set_grad_enabled(not self._freeze):
            # Initial layers
            x = self.resnet.conv1(x)
            x = self.resnet.bn1(x)
            x = self.resnet.relu(x)
            x = self.resnet.maxpool(x)
            
            # ResNet blocks
            x = self.resnet.layer1(x)
            if self.output_layer == "layer1":
                return x
            
            x = self.resnet.layer2(x)
            if self.output_layer == "layer2":
                return x
            
            x = self.resnet.layer3(x)
            if self.output_layer == "layer3":
                return x
            
            x = self.resnet.layer4(x)
            if self.output_layer == "layer4":
                # Reshape for cross-attention: (B, C, H, W) -> (B, H*W, C)
                B, C, H, W = x.shape
                return x.flatten(2).transpose(1, 2)  # (B, H*W, C)
            
            x = self.resnet.avgpool(x)
            x = x.flatten(1)
            return x  # (B, 512)


@register_encoder("resnet50")
class ResNet50Encoder(BaseImageEncoder):
    """ResNet-50 encoder variant."""
    
    def __init__(
        self,
        pretrained: bool = True,
        freeze: bool = True,
        **kwargs
    ):
        super().__init__(freeze=freeze)
        
        weights = models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
        self.resnet = models.resnet50(weights=weights)
        self.resnet.fc = nn.Identity()
        
        self._output_dim = 2048
        self._input_size = (224, 224)
        
        if freeze:
            self.freeze_parameters()
        
        self.normalize = transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    
    @property
    def output_dim(self) -> int:
        return self._output_dim
    
    @property
    def input_size(self) -> Tuple[int, int]:
        return self._input_size
    
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        x = self.normalize(x)
        with torch.set_grad_enabled(not self._freeze):
            x = self.resnet.conv1(x)
            x = self.resnet.bn1(x)
            x = self.resnet.relu(x)
            x = self.resnet.maxpool(x)
            x = self.resnet.layer1(x)
            x = self.resnet.layer2(x)
            x = self.resnet.layer3(x)
            x = self.resnet.layer4(x)
            # Reshape for cross-attention
            B, C, H, W = x.shape
            return x.flatten(2).transpose(1, 2)
