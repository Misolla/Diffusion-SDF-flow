"""
Convolutional VAE for Latent Compression

Compresses tri-plane features into a compact latent vector z,
with KL divergence regularization toward a Gaussian prior.

The VAE latent space is where the Flow Matching model operates.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Dict


class ConvBlock(nn.Module):
    """Convolutional block with BatchNorm and ReLU."""
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1
    ):
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels, out_channels,
            kernel_size, stride, padding
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.LeakyReLU(0.2, inplace=True)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class ConvTransposeBlock(nn.Module):
    """Transposed convolution block for upsampling."""
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 4,
        stride: int = 2,
        padding: int = 1
    ):
        super().__init__()
        self.conv = nn.ConvTranspose2d(
            in_channels, out_channels,
            kernel_size, stride, padding
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.LeakyReLU(0.2, inplace=True)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class VAEEncoder(nn.Module):
    """
    VAE Encoder: Plane features -> mean and log variance.
    
    Takes concatenated tri-plane features and outputs
    parameters for the latent distribution.
    """
    
    def __init__(
        self,
        input_channels: int = 256 * 3,  # Three planes concatenated
        hidden_channels: list = [256, 512, 512, 256],
        latent_dim: int = 256
    ):
        super().__init__()
        
        self.latent_dim = latent_dim
        
        # Convolutional encoder
        layers = []
        in_ch = input_channels
        for out_ch in hidden_channels:
            layers.append(ConvBlock(in_ch, out_ch, stride=2))
            in_ch = out_ch
        
        self.encoder = nn.Sequential(*layers)
        
        # After 4 layers of stride-2 conv on 64x64:
        # 64 -> 32 -> 16 -> 8 -> 4
        self.flatten_size = hidden_channels[-1] * 4 * 4
        
        # Output mean and log variance
        self.fc_mu = nn.Linear(self.flatten_size, latent_dim)
        self.fc_logvar = nn.Linear(self.flatten_size, latent_dim)
    
    def forward(self, planes: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Encode plane features to latent distribution parameters.
        
        Args:
            planes: (B, C, H, W, 3) tri-plane features
                   or (B, C*3, H, W) concatenated planes
        
        Returns:
            mu: (B, latent_dim) mean
            logvar: (B, latent_dim) log variance
        """
        # Handle both formats
        if planes.dim() == 5:
            # (B, C, H, W, 3) -> (B, C*3, H, W)
            B, C, H, W, _ = planes.shape
            planes = planes.permute(0, 1, 4, 2, 3).reshape(B, C * 3, H, W)
        
        # Encode
        x = self.encoder(planes)
        x = x.view(x.size(0), -1)
        
        mu = self.fc_mu(x)
        logvar = self.fc_logvar(x)
        
        return mu, logvar


class VAEDecoder(nn.Module):
    """
    VAE Decoder: Latent vector -> reconstructed plane features.
    """
    
    def __init__(
        self,
        latent_dim: int = 256,
        hidden_channels: list = [256, 512, 512, 256],
        output_channels: int = 256 * 3,
        output_size: int = 64
    ):
        super().__init__()
        
        self.output_size = output_size
        
        # Project latent to spatial
        self.fc = nn.Linear(latent_dim, hidden_channels[0] * 4 * 4)
        
        # Transposed convolutions for upsampling
        layers = []
        in_ch = hidden_channels[0]
        for out_ch in hidden_channels[1:]:
            layers.append(ConvTransposeBlock(in_ch, out_ch))
            in_ch = out_ch
        
        # Final layer without activation
        layers.append(nn.ConvTranspose2d(in_ch, output_channels, 4, 2, 1))
        
        self.decoder = nn.Sequential(*layers)
    
    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """
        Decode latent vector to plane features.
        
        Args:
            z: (B, latent_dim) latent vector
        
        Returns:
            (B, C*3, H, W) reconstructed plane features
        """
        x = self.fc(z)
        x = x.view(x.size(0), -1, 4, 4)
        x = self.decoder(x)
        return x


class ConvVAE(nn.Module):
    """
    Convolutional VAE for plane feature compression.
    
    Architecture:
    - Encoder: Conv layers -> mean, logvar
    - Reparameterization: z = mu + std * eps
    - Decoder: z -> reconstructed planes
    
    The latent dimension is 256 per plane, giving total 768 for 3 planes.
    """
    
    def __init__(
        self,
        input_channels: int = 256,
        latent_dim: int = 256,
        hidden_channels: list = [256, 512, 512, 256],
        kl_weight: float = 1e-5,
        prior_std: float = 0.25
    ):
        """
        Args:
            input_channels: Features per plane
            latent_dim: Latent dimension per plane (total = latent_dim * 3)
            hidden_channels: Hidden layer channels
            kl_weight: Weight for KL divergence loss (beta in beta-VAE)
            prior_std: Standard deviation of prior N(0, prior_std^2)
        """
        super().__init__()
        
        self.input_channels = input_channels
        self.latent_dim = latent_dim
        self.total_latent_dim = latent_dim * 3
        self.kl_weight = kl_weight
        self.prior_std = prior_std
        
        # Encoder and decoder
        self.encoder = VAEEncoder(
            input_channels=input_channels * 3,
            hidden_channels=hidden_channels,
            latent_dim=latent_dim * 3
        )
        
        self.decoder = VAEDecoder(
            latent_dim=latent_dim * 3,
            hidden_channels=list(reversed(hidden_channels)),
            output_channels=input_channels * 3
        )
    
    def encode(self, planes: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode planes to latent distribution parameters."""
        return self.encoder(planes)
    
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decode latent vector to planes."""
        return self.decoder(z)
    
    def reparameterize(
        self,
        mu: torch.Tensor,
        logvar: torch.Tensor,
        training: bool = True
    ) -> torch.Tensor:
        """
        Reparameterization trick: z = mu + std * eps
        
        Args:
            mu: Mean of latent distribution
            logvar: Log variance of latent distribution
            training: If False, just return mean (deterministic)
        
        Returns:
            Sampled latent vector
        """
        if training:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            return mu + std * eps
        else:
            return mu
    
    def forward(
        self,
        planes: torch.Tensor,
        return_all: bool = False
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass through VAE.
        
        Args:
            planes: (B, C, H, W, 3) tri-plane features
            return_all: Return all intermediate values
        
        Returns:
            Dictionary with:
            - 'z': sampled latent vector
            - 'mu': mean
            - 'logvar': log variance
            - 'planes_recon': reconstructed planes (if return_all)
        """
        # Encode
        mu, logvar = self.encode(planes)
        
        # Sample
        z = self.reparameterize(mu, logvar, self.training)
        
        result = {
            'z': z,
            'mu': mu,
            'logvar': logvar
        }
        
        if return_all:
            # Decode
            planes_recon = self.decode(z)
            result['planes_recon'] = planes_recon
        
        return result
    
    def compute_kl_loss(
        self,
        mu: torch.Tensor,
        logvar: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute KL divergence from posterior to prior.
        
        KL(q(z|x) || p(z)) where:
        - q(z|x) = N(mu, exp(logvar))
        - p(z) = N(0, prior_std^2)
        
        Returns:
            KL divergence (scalar)
        """
        # Prior variance
        prior_var = self.prior_std ** 2
        
        # KL divergence for diagonal Gaussians
        kl = -0.5 * torch.sum(
            1 + logvar - torch.log(torch.tensor(prior_var)) 
            - (mu ** 2 + torch.exp(logvar)) / prior_var,
            dim=-1
        )
        
        return kl.mean() * self.kl_weight
    
    def sample(self, num_samples: int, device: torch.device) -> torch.Tensor:
        """
        Sample latent vectors from prior.
        
        Args:
            num_samples: Number of samples
            device: Device to create tensor on
        
        Returns:
            (num_samples, total_latent_dim) sampled latents
        """
        z = torch.randn(num_samples, self.total_latent_dim, device=device)
        z = z * self.prior_std  # Scale by prior std
        return z
    
    def get_latent_from_planes(
        self,
        planes: torch.Tensor,
        deterministic: bool = True
    ) -> torch.Tensor:
        """
        Extract latent vector from planes.
        
        Args:
            planes: Input plane features
            deterministic: If True, use mean instead of sampling
        
        Returns:
            Latent vector
        """
        mu, logvar = self.encode(planes)
        if deterministic:
            return mu
        return self.reparameterize(mu, logvar, training=True)
