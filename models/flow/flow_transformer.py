"""
Flow Transformer

Transformer architecture for predicting velocity fields in flow matching.
Supports conditional generation via cross-attention.

Based on DALLE-2 prior architecture but adapted for:
- Velocity prediction instead of denoising
- Point cloud / image conditioning via cross-attention
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional
import math


class SinusoidalTimeEmbedding(nn.Module):
    """
    Sinusoidal positional embedding for time.
    
    Maps scalar time t to a high-dimensional embedding,
    similar to positional encoding in transformers.
    """
    
    def __init__(self, dim: int, max_period: float = 10000.0):
        super().__init__()
        self.dim = dim
        self.max_period = max_period
    
    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """
        Args:
            t: (batch,) time values in [0, 1]
        
        Returns:
            (batch, dim) time embeddings
        """
        half_dim = self.dim // 2
        
        # Frequency bands
        freqs = torch.exp(
            -math.log(self.max_period) *
            torch.arange(half_dim, device=t.device) / half_dim
        )
        
        # Compute embeddings
        args = t.unsqueeze(-1) * freqs.unsqueeze(0)
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        
        return embedding


class TimeEmbedding(nn.Module):
    """
    Time embedding with MLP projection.
    
    First applies sinusoidal encoding, then projects through MLP.
    """
    
    def __init__(self, embed_dim: int, hidden_dim: int):
        super().__init__()
        self.sinusoidal = SinusoidalTimeEmbedding(embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
    
    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """
        Args:
            t: (batch,) time values
        
        Returns:
            (batch, hidden_dim) time embeddings
        """
        emb = self.sinusoidal(t)
        return self.mlp(emb)


class FlowTransformerBlock(nn.Module):
    """
    Single transformer block for flow matching.
    
    Structure:
    1. Self-attention on latent tokens
    2. Cross-attention with condition (optional)
    3. Feed-forward network
    
    Uses pre-norm (LayerNorm before attention).
    """
    
    def __init__(
        self,
        hidden_dim: int,
        num_heads: int = 8,
        dropout: float = 0.1,
        condition_dim: Optional[int] = None
    ):
        """
        Args:
            hidden_dim: Hidden dimension
            num_heads: Number of attention heads
            dropout: Dropout probability
            condition_dim: Dimension of conditioning features (if used)
        """
        super().__init__()
        
        self.hidden_dim = hidden_dim
        self.has_cross_attention = condition_dim is not None
        
        # Self-attention
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.self_attn = nn.MultiheadAttention(
            hidden_dim,
            num_heads,
            dropout=dropout,
            batch_first=True
        )
        
        # Cross-attention (optional)
        if self.has_cross_attention:
            self.norm2 = nn.LayerNorm(hidden_dim)
            self.cross_attn = nn.MultiheadAttention(
                hidden_dim,
                num_heads,
                dropout=dropout,
                batch_first=True,
                kdim=condition_dim,
                vdim=condition_dim
            )
        
        # Feed-forward
        self.norm3 = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.Dropout(dropout)
        )
        
        # Time modulation (scale and shift)
        self.time_proj = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim * 2)
        )
    
    def forward(
        self,
        x: torch.Tensor,
        t_emb: torch.Tensor,
        condition: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: (batch, seq_len, hidden_dim) input tokens
            t_emb: (batch, hidden_dim) time embedding
            condition: (batch, cond_len, condition_dim) conditioning features
        
        Returns:
            (batch, seq_len, hidden_dim) output tokens
        """
        # Time modulation (AdaLN-style)
        t_params = self.time_proj(t_emb)
        scale, shift = t_params.chunk(2, dim=-1)
        scale = scale.unsqueeze(1)  # (batch, 1, hidden_dim)
        shift = shift.unsqueeze(1)
        
        # Self-attention with time modulation
        x_norm = self.norm1(x) * (1 + scale) + shift
        attn_out, _ = self.self_attn(x_norm, x_norm, x_norm)
        x = x + attn_out
        
        # Cross-attention (if condition provided)
        if self.has_cross_attention and condition is not None:
            x_norm = self.norm2(x)
            cross_out, _ = self.cross_attn(x_norm, condition, condition)
            x = x + cross_out
        
        # Feed-forward
        x_norm = self.norm3(x) * (1 + scale) + shift
        x = x + self.ffn(x_norm)
        
        return x


class FlowTransformer(nn.Module):
    """
    Full Flow Transformer for velocity prediction.
    
    Takes noisy latent z_t and time t, predicts velocity v_θ(z_t, t).
    Optionally conditioned on point cloud / image features.
    """
    
    def __init__(
        self,
        latent_dim: int = 768,
        hidden_dim: int = 768,
        num_blocks: int = 6,
        num_heads: int = 12,
        dropout: float = 0.1,
        time_embed_dim: int = 256,
        condition_dim: Optional[int] = None,
        num_latent_tokens: int = 1
    ):
        """
        Args:
            latent_dim: Dimension of input/output latent vectors
            hidden_dim: Hidden dimension of transformer
            num_blocks: Number of transformer blocks
            num_heads: Number of attention heads
            dropout: Dropout probability
            time_embed_dim: Dimension of time embedding
            condition_dim: Dimension of conditioning (None for unconditional)
            num_latent_tokens: Number of tokens to represent latent
        """
        super().__init__()
        
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.num_latent_tokens = num_latent_tokens
        self.condition_dim = condition_dim
        
        # Input projection
        self.input_proj = nn.Linear(latent_dim, hidden_dim * num_latent_tokens)
        
        # Time embedding
        self.time_embed = TimeEmbedding(time_embed_dim, hidden_dim)
        
        # Transformer blocks
        self.blocks = nn.ModuleList([
            FlowTransformerBlock(
                hidden_dim=hidden_dim,
                num_heads=num_heads,
                dropout=dropout,
                condition_dim=condition_dim
            )
            for _ in range(num_blocks)
        ])
        
        # Output projection
        self.norm_out = nn.LayerNorm(hidden_dim)
        self.output_proj = nn.Linear(hidden_dim * num_latent_tokens, latent_dim)
        
        # Initialize output to near-zero
        nn.init.zeros_(self.output_proj.weight)
        nn.init.zeros_(self.output_proj.bias)
    
    def forward(
        self,
        z: torch.Tensor,
        t: torch.Tensor,
        condition: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Predict velocity at (z, t).
        
        Args:
            z: (batch, latent_dim) noisy latent
            t: (batch,) time values in [0, 1]
            condition: (batch, num_tokens, condition_dim) conditioning features
        
        Returns:
            (batch, latent_dim) predicted velocity
        """
        batch_size = z.shape[0]
        
        # Project input to hidden dimension
        h = self.input_proj(z)  # (batch, hidden_dim * num_tokens)
        h = h.view(batch_size, self.num_latent_tokens, self.hidden_dim)
        
        # Time embedding
        t_emb = self.time_embed(t)  # (batch, hidden_dim)
        
        # Transformer blocks
        for block in self.blocks:
            h = block(h, t_emb, condition)
        
        # Output projection
        h = self.norm_out(h)
        h = h.view(batch_size, -1)  # (batch, hidden_dim * num_tokens)
        v = self.output_proj(h)  # (batch, latent_dim)
        
        return v


class FlowTransformerWithTokens(nn.Module):
    """
    Alternative Flow Transformer that treats latent as multiple tokens.
    
    Better for larger latent dimensions by chunking into tokens.
    """
    
    def __init__(
        self,
        latent_dim: int = 768,
        token_dim: int = 128,
        hidden_dim: int = 512,
        num_blocks: int = 6,
        num_heads: int = 8,
        dropout: float = 0.1,
        time_embed_dim: int = 256,
        condition_dim: Optional[int] = None
    ):
        super().__init__()
        
        self.latent_dim = latent_dim
        self.token_dim = token_dim
        self.num_tokens = latent_dim // token_dim
        
        assert latent_dim % token_dim == 0, \
            f"latent_dim ({latent_dim}) must be divisible by token_dim ({token_dim})"
        
        # Token embedding
        self.token_embed = nn.Linear(token_dim, hidden_dim)
        
        # Positional embedding for tokens
        self.pos_embed = nn.Parameter(
            torch.randn(1, self.num_tokens, hidden_dim) * 0.02
        )
        
        # Time embedding
        self.time_embed = TimeEmbedding(time_embed_dim, hidden_dim)
        
        # Transformer blocks
        self.blocks = nn.ModuleList([
            FlowTransformerBlock(
                hidden_dim=hidden_dim,
                num_heads=num_heads,
                dropout=dropout,
                condition_dim=condition_dim
            )
            for _ in range(num_blocks)
        ])
        
        # Output projection
        self.norm_out = nn.LayerNorm(hidden_dim)
        self.output_proj = nn.Linear(hidden_dim, token_dim)
    
    def forward(
        self,
        z: torch.Tensor,
        t: torch.Tensor,
        condition: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Predict velocity.
        
        Args:
            z: (batch, latent_dim) noisy latent
            t: (batch,) time
            condition: (batch, cond_len, condition_dim) conditioning
        
        Returns:
            (batch, latent_dim) predicted velocity
        """
        batch_size = z.shape[0]
        
        # Reshape to tokens
        z_tokens = z.view(batch_size, self.num_tokens, self.token_dim)
        
        # Embed tokens
        h = self.token_embed(z_tokens)  # (batch, num_tokens, hidden_dim)
        h = h + self.pos_embed
        
        # Time embedding
        t_emb = self.time_embed(t)
        
        # Transformer blocks
        for block in self.blocks:
            h = block(h, t_emb, condition)
        
        # Output projection
        h = self.norm_out(h)
        v_tokens = self.output_proj(h)  # (batch, num_tokens, token_dim)
        
        # Reshape back
        v = v_tokens.view(batch_size, self.latent_dim)
        
        return v
