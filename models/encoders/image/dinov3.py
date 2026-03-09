"""
DINOv3 Image Encoder

Uses Meta's DINOv3 pretrained vision transformer for extracting
rich image features for conditioning in shape generation.

DINOv3 provides superior geometric understanding compared to
classification-pretrained models like ResNet-18.

Model variants available:
- facebook/dinov3-vits16-pretrain-lvd1689m (21.6M params) - Small
- facebook/dinov3-vitb16-pretrain-lvd1689m (86M params) - Base
- facebook/dinov3-vitl16-pretrain-lvd1689m (307M params) - Large
- facebook/dinov3-vit7b16-pretrain-lvd1689m (7B params) - Giant
"""

import torch
import torch.nn as nn
from typing import Optional, Tuple, List, Union
import numpy as np

try:
    from transformers import AutoModel, AutoImageProcessor
    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False

from ..base_encoder import BaseImageEncoder
from ..registry import register_encoder


@register_encoder("dinov3")
class DINOv3Encoder(BaseImageEncoder):
    """
    DINOv3 encoder wrapper for image conditioning.
    
    Features:
    - Self-supervised pretrained on 1.7B images
    - Rich geometric and semantic features
    - Multiple model sizes available
    - Returns patch tokens for cross-attention
    """
    
    # Output dimensions for different model variants
    MODEL_DIMS = {
        "facebook/dinov3-vits16-pretrain-lvd1689m": 384,
        "facebook/dinov3-vitb16-pretrain-lvd1689m": 768,
        "facebook/dinov3-vitl16-pretrain-lvd1689m": 1024,
        "facebook/dinov3-vit7b16-pretrain-lvd1689m": 1280,
    }
    
    def __init__(
        self,
        model_name: str = "facebook/dinov3-vits16-pretrain-lvd1689m",
        freeze: bool = True,
        output_cls_token: bool = False,
        use_registers: bool = False,
        **kwargs
    ):
        """
        Initialize DINOv3 encoder.
        
        Args:
            model_name: HuggingFace model name or path
            freeze: Whether to freeze pretrained weights
            output_cls_token: If True, only return CLS token (global feature)
                            If False, return all patch tokens (for cross-attention)
            use_registers: Whether to use register tokens (if available)
        """
        super().__init__(freeze=freeze)
        
        if not HAS_TRANSFORMERS:
            raise ImportError(
                "transformers library required for DINOv3. "
                "Install with: pip install transformers>=4.56.0"
            )
        
        self.model_name = model_name
        self.output_cls_token = output_cls_token
        self.use_registers = use_registers
        
        # Determine output dimension
        self._output_dim = self.MODEL_DIMS.get(model_name, 384)
        
        # Load processor and model
        self.processor = AutoImageProcessor.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        
        # Freeze if requested
        if freeze:
            self.freeze_parameters()
        
        # Store input size from processor
        self._input_size = (
            self.processor.size.get("height", 224),
            self.processor.size.get("width", 224)
        )
    
    @property
    def output_dim(self) -> int:
        return self._output_dim
    
    @property
    def input_size(self) -> Tuple[int, int]:
        return self._input_size
    
    def preprocess(
        self,
        images: Union[torch.Tensor, List, np.ndarray]
    ) -> torch.Tensor:
        """
        Preprocess images for the model.
        
        Args:
            images: Input images in various formats:
                   - torch.Tensor: (B, C, H, W) in [0, 1] or [0, 255]
                   - List of PIL images
                   - numpy array
        
        Returns:
            Preprocessed tensor ready for the model
        """
        if isinstance(images, torch.Tensor):
            # Convert to list of numpy arrays for processor
            if images.max() <= 1.0:
                images = (images * 255).byte()
            images = images.permute(0, 2, 3, 1).cpu().numpy()
            images = [img for img in images]
        
        processed = self.processor(
            images=images,
            return_tensors="pt"
        )
        return processed["pixel_values"]
    
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """
        Encode images to feature representations.
        
        Args:
            x: Preprocessed image tensor (batch, channels, height, width)
        
        Returns:
            If output_cls_token=True: (batch, output_dim) - global feature
            If output_cls_token=False: (batch, num_patches, output_dim) - patch features
        """
        # Get device from input
        device = x.device
        
        # Ensure model is on same device
        if next(self.model.parameters()).device != device:
            self.model = self.model.to(device)
        
        # Forward pass
        with torch.set_grad_enabled(not self._freeze):
            outputs = self.model(pixel_values=x)
        
        # Extract features
        if self.output_cls_token:
            # Return only CLS token (global representation)
            return outputs.last_hidden_state[:, 0]  # (B, dim)
        else:
            # Return all patch tokens (for cross-attention conditioning)
            # Skip CLS token (index 0)
            return outputs.last_hidden_state[:, 1:]  # (B, num_patches, dim)
    
    def encode_with_preprocessing(
        self,
        images: Union[torch.Tensor, List, np.ndarray]
    ) -> torch.Tensor:
        """
        Convenience method that handles preprocessing and encoding.
        
        Args:
            images: Raw input images
        
        Returns:
            Encoded features
        """
        # Get device
        device = next(self.model.parameters()).device
        
        # Preprocess
        x = self.preprocess(images).to(device)
        
        # Encode
        return self.encode(x)


@register_encoder("dinov2")
class DINOv2Encoder(BaseImageEncoder):
    """
    DINOv2 encoder (fallback if DINOv3 is not available).
    
    Similar interface to DINOv3 but uses DINOv2 models.
    """
    
    MODEL_DIMS = {
        "facebook/dinov2-small": 384,
        "facebook/dinov2-base": 768,
        "facebook/dinov2-large": 1024,
        "facebook/dinov2-giant": 1536,
    }
    
    def __init__(
        self,
        model_name: str = "facebook/dinov2-small",
        freeze: bool = True,
        output_cls_token: bool = False,
        **kwargs
    ):
        super().__init__(freeze=freeze)
        
        if not HAS_TRANSFORMERS:
            raise ImportError(
                "transformers library required. "
                "Install with: pip install transformers"
            )
        
        self.model_name = model_name
        self.output_cls_token = output_cls_token
        self._output_dim = self.MODEL_DIMS.get(model_name, 384)
        
        self.processor = AutoImageProcessor.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        
        if freeze:
            self.freeze_parameters()
        
        self._input_size = (224, 224)
    
    @property
    def output_dim(self) -> int:
        return self._output_dim
    
    @property
    def input_size(self) -> Tuple[int, int]:
        return self._input_size
    
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        device = x.device
        if next(self.model.parameters()).device != device:
            self.model = self.model.to(device)
        
        with torch.set_grad_enabled(not self._freeze):
            outputs = self.model(pixel_values=x)
        
        if self.output_cls_token:
            return outputs.last_hidden_state[:, 0]
        else:
            return outputs.last_hidden_state[:, 1:]
