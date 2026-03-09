"""
Conditional Flow Matching

Implements the CFM objective for training generative models.
Much simpler and faster than DDPM while achieving similar or better quality.

Key equations:
- Linear interpolation: z_t = (1-t)*ε + t*z_1
- Target velocity: u_t = z_1 - ε
- Loss: ||v_θ(z_t, t) - (z_1 - ε)||²

Reference: Flow Matching for Generative Modeling (Lipman et al., 2022)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Callable


class ConditionalFlowMatching:
    """
    Conditional Flow Matching (CFM) training objective.
    
    Learns a velocity field v_θ(z, t) that transports noise to data
    along straight paths.
    """
    
    def __init__(
        self,
        sigma_min: float = 0.001,
        path_type: str = "linear"  # "linear" or "optimal_transport"
    ):
        """
        Args:
            sigma_min: Minimum noise level (for numerical stability)
            path_type: Type of interpolation path
        """
        self.sigma_min = sigma_min
        self.path_type = path_type
    
    def sample_time(
        self,
        batch_size: int,
        device: torch.device
    ) -> torch.Tensor:
        """
        Sample time uniformly from [0, 1].
        
        Returns:
            (batch_size, 1) time values
        """
        t = torch.rand(batch_size, 1, device=device)
        return t
    
    def sample_noise(self, z: torch.Tensor) -> torch.Tensor:
        """
        Sample noise from standard Gaussian.
        
        Args:
            z: Data tensor to match shape
        
        Returns:
            Noise tensor with same shape as z
        """
        return torch.randn_like(z)
    
    def interpolate(
        self,
        z0: torch.Tensor,
        z1: torch.Tensor,
        t: torch.Tensor
    ) -> torch.Tensor:
        """
        Interpolate between noise (z0) and data (z1).
        
        Uses linear interpolation: z_t = (1-t)*z0 + t*z1
        
        Args:
            z0: Noise tensor (source)
            z1: Data tensor (target)
            t: Time values in [0, 1]
        
        Returns:
            Interpolated tensor z_t
        """
        # Expand t for broadcasting
        while t.dim() < z1.dim():
            t = t.unsqueeze(-1)
        
        if self.path_type == "linear":
            # Linear interpolation with small noise floor
            sigma_t = 1 - (1 - self.sigma_min) * t
            z_t = t * z1 + sigma_t * z0
        else:
            # Standard linear
            z_t = (1 - t) * z0 + t * z1
        
        return z_t
    
    def compute_target_velocity(
        self,
        z0: torch.Tensor,
        z1: torch.Tensor,
        t: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute target velocity for CFM loss.
        
        For linear path: u_t = z1 - z0
        
        Args:
            z0: Noise tensor
            z1: Data tensor
            t: Time values (unused for linear path)
        
        Returns:
            Target velocity
        """
        if self.path_type == "linear":
            # Derivative of linear interpolation
            return z1 - (1 - self.sigma_min) * z0
        else:
            return z1 - z0
    
    def get_train_tuple(
        self,
        z1: torch.Tensor,
        condition: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """
        Get training tuple for one CFM step.
        
        Args:
            z1: Data samples (target latent vectors)
            condition: Optional conditioning information
        
        Returns:
            z_t: Interpolated samples
            t: Time values
            target: Target velocities
            condition: Conditioning (passed through)
        """
        batch_size = z1.shape[0]
        device = z1.device
        
        # Sample noise and time
        z0 = self.sample_noise(z1)
        t = self.sample_time(batch_size, device)
        
        # Interpolate
        z_t = self.interpolate(z0, z1, t)
        
        # Target velocity
        target = self.compute_target_velocity(z0, z1, t)
        
        return z_t, t, target, condition
    
    def loss(
        self,
        model: nn.Module,
        z1: torch.Tensor,
        condition: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Compute CFM loss.
        
        L = E[||v_θ(z_t, t, c) - (z1 - z0)||²]
        
        Args:
            model: Velocity prediction model
            z1: Data samples
            condition: Optional conditioning
        
        Returns:
            Loss value (scalar)
        """
        # Get training tuple
        z_t, t, target, cond = self.get_train_tuple(z1, condition)
        
        # Predict velocity
        v_pred = model(z_t, t.squeeze(-1), cond)
        
        # MSE loss
        loss = F.mse_loss(v_pred, target)
        
        return loss
    
    def loss_with_weights(
        self,
        model: nn.Module,
        z1: torch.Tensor,
        condition: Optional[torch.Tensor] = None,
        time_weights: Optional[Callable[[torch.Tensor], torch.Tensor]] = None
    ) -> torch.Tensor:
        """
        Compute CFM loss with optional time-dependent weighting.
        
        Args:
            model: Velocity prediction model
            z1: Data samples
            condition: Optional conditioning
            time_weights: Function mapping t -> weights
        
        Returns:
            Weighted loss value
        """
        z_t, t, target, cond = self.get_train_tuple(z1, condition)
        v_pred = model(z_t, t.squeeze(-1), cond)
        
        # Per-sample loss
        loss = (v_pred - target).pow(2).mean(dim=-1)  # (batch,)
        
        # Apply time weights
        if time_weights is not None:
            weights = time_weights(t.squeeze(-1))
            loss = loss * weights
        
        return loss.mean()


class OptimalTransportCFM(ConditionalFlowMatching):
    """
    Optimal Transport Conditional Flow Matching.
    
    Uses mini-batch optimal transport coupling instead of
    independent noise sampling. Can improve generation quality.
    """
    
    def __init__(self, sigma_min: float = 0.001, reg: float = 0.05):
        super().__init__(sigma_min, path_type="optimal_transport")
        self.reg = reg  # Entropy regularization
    
    def compute_ot_plan(
        self,
        z0: torch.Tensor,
        z1: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute optimal transport plan using Sinkhorn algorithm.
        
        Returns permutation indices for z0 to match z1.
        """
        # Cost matrix (squared Euclidean distance)
        cost = torch.cdist(z0, z1, p=2).pow(2)
        
        # Sinkhorn iterations
        n = z0.shape[0]
        K = torch.exp(-cost / self.reg)
        
        u = torch.ones(n, device=z0.device)
        v = torch.ones(n, device=z0.device)
        
        for _ in range(50):
            u = 1.0 / (K @ v + 1e-8)
            v = 1.0 / (K.T @ u + 1e-8)
        
        # Transport plan
        P = torch.diag(u) @ K @ torch.diag(v)
        
        # Get permutation (argmax per row)
        perm = P.argmax(dim=1)
        
        return perm
    
    def get_train_tuple(
        self,
        z1: torch.Tensor,
        condition: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Get training tuple with OT coupling."""
        batch_size = z1.shape[0]
        device = z1.device
        
        # Sample noise
        z0 = self.sample_noise(z1)
        
        # Compute OT plan and reorder z0
        perm = self.compute_ot_plan(z0, z1)
        z0_matched = z0[perm]
        
        # Sample time
        t = self.sample_time(batch_size, device)
        
        # Interpolate with matched pairs
        z_t = self.interpolate(z0_matched, z1, t)
        target = self.compute_target_velocity(z0_matched, z1, t)
        
        return z_t, t, target, condition


class RectifiedFlow(ConditionalFlowMatching):
    """
    Rectified Flow variant of flow matching.
    
    Uses straight line interpolation and can be iteratively
    refined by "reflow" procedure.
    """
    
    def __init__(self, sigma_min: float = 0.0):
        super().__init__(sigma_min, path_type="linear")
        # Rectified flow uses exact straight paths (sigma_min=0)
        self.sigma_min = sigma_min
    
    def interpolate(
        self,
        z0: torch.Tensor,
        z1: torch.Tensor,
        t: torch.Tensor
    ) -> torch.Tensor:
        """Exact linear interpolation."""
        while t.dim() < z1.dim():
            t = t.unsqueeze(-1)
        return (1 - t) * z0 + t * z1
    
    def compute_target_velocity(
        self,
        z0: torch.Tensor,
        z1: torch.Tensor,
        t: torch.Tensor
    ) -> torch.Tensor:
        """Constant velocity along straight path."""
        return z1 - z0
