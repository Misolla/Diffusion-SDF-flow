"""
Encoder Registry

Central registry for all encoders. Allows easy swapping of encoders
by changing the config file.

Usage:
    encoder = get_encoder("dinov3", freeze=True)
    encoder = get_encoder("point_mae", checkpoint="path/to/weights.pth")
"""

from typing import Dict, Type, Any, Optional
import torch.nn as nn

from .base_encoder import BaseEncoder


# Global registry for all encoders
ENCODER_REGISTRY: Dict[str, Type[BaseEncoder]] = {}


def register_encoder(name: str):
    """
    Decorator to register an encoder class.
    
    Usage:
        @register_encoder("my_encoder")
        class MyEncoder(BaseEncoder):
            ...
    """
    def decorator(cls: Type[BaseEncoder]) -> Type[BaseEncoder]:
        if name in ENCODER_REGISTRY:
            raise ValueError(f"Encoder '{name}' is already registered")
        ENCODER_REGISTRY[name] = cls
        return cls
    return decorator


def get_encoder(name: str, **kwargs) -> BaseEncoder:
    """
    Get an encoder by name.
    
    Args:
        name: Encoder name (e.g., "dinov3", "point_mae", "resnet18")
        **kwargs: Arguments passed to the encoder constructor
    
    Returns:
        Instantiated encoder
    
    Example:
        # Get DINOv3 encoder
        encoder = get_encoder("dinov3", freeze=True)
        
        # Get Point-MAE encoder
        encoder = get_encoder("point_mae", checkpoint="weights.pth")
    """
    if name not in ENCODER_REGISTRY:
        available = list(ENCODER_REGISTRY.keys())
        raise ValueError(
            f"Unknown encoder: '{name}'. Available encoders: {available}"
        )
    
    return ENCODER_REGISTRY[name](**kwargs)


def get_encoder_from_config(config: dict) -> BaseEncoder:
    """
    Get an encoder from a config dictionary.
    
    Args:
        config: Dictionary with 'type' key and encoder arguments
                e.g., {"type": "dinov3", "freeze": True}
    
    Returns:
        Instantiated encoder
    """
    config = config.copy()
    encoder_type = config.pop("type")
    return get_encoder(encoder_type, **config)


def list_encoders() -> list:
    """List all registered encoders."""
    return list(ENCODER_REGISTRY.keys())


def register_all_encoders():
    """
    Import and register all encoder modules.
    This function should be called once at startup.
    """
    # Import modules to trigger @register_encoder decorators
    from .image import dinov3, resnet
    from .pointcloud import point_mae, pointnet


# Auto-register on import
register_all_encoders()


# Convenience function to create encoder pairs for conditioning
def create_conditioning_encoders(
    image_config: Optional[dict] = None,
    point_config: Optional[dict] = None
) -> dict:
    """
    Create encoders for conditional generation.
    
    Args:
        image_config: Config for image encoder (optional)
        point_config: Config for point cloud encoder (optional)
    
    Returns:
        Dictionary with 'image_encoder' and/or 'point_encoder' keys
    """
    encoders = {}
    
    if image_config is not None:
        encoders["image_encoder"] = get_encoder_from_config(image_config)
    
    if point_config is not None:
        encoders["point_encoder"] = get_encoder_from_config(point_config)
    
    return encoders
