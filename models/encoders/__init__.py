"""
Modular Encoder System

Supports easy swapping of encoders via registry pattern.
"""

from .registry import get_encoder, ENCODER_REGISTRY
from .base_encoder import BaseEncoder
