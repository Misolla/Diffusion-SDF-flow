"""
ODE Solvers for Flow Matching

Numerical integrators for sampling from learned velocity fields.
At inference time, we solve: dz/dt = v_θ(z, t) from t=0 to t=1.

Available solvers:
- Euler (1st order, fastest)
- Midpoint/RK2 (2nd order)
- RK4 (4th order, most accurate)
"""

import torch
import torch.nn as nn
from typing import Optional, Callable, List


class ODESolver:
    """
    ODE Solver for flow matching inference.
    
    Integrates the learned velocity field from noise to data.
    """
    
    def __init__(
        self,
        num_steps: int = 20,
        solver_type: str = "euler"
    ):
        """
        Args:
            num_steps: Number of integration steps
            solver_type: "euler", "midpoint", "rk4", or "adaptive"
        """
        self.num_steps = num_steps
        self.solver_type = solver_type
    
    def solve(
        self,
        model: nn.Module,
        z0: torch.Tensor,
        condition: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Solve ODE from t=0 to t=1.
        
        Args:
            model: Velocity prediction model v_θ(z, t, c)
            z0: Initial noise (at t=0)
            condition: Optional conditioning
        
        Returns:
            z1: Generated samples (at t=1)
        """
        if self.solver_type == "euler":
            return euler_solve(model, z0, condition, self.num_steps)
        elif self.solver_type == "midpoint":
            return midpoint_solve(model, z0, condition, self.num_steps)
        elif self.solver_type == "rk4":
            return rk4_solve(model, z0, condition, self.num_steps)
        elif self.solver_type == "heun":
            return heun_solve(model, z0, condition, self.num_steps)
        else:
            raise ValueError(f"Unknown solver: {self.solver_type}")
    
    def solve_reverse(
        self,
        model: nn.Module,
        z1: torch.Tensor,
        condition: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Solve ODE in reverse (from t=1 to t=0).
        
        Useful for encoding data back to noise space.
        """
        return euler_solve_reverse(model, z1, condition, self.num_steps)
    
    def get_trajectory(
        self,
        model: nn.Module,
        z0: torch.Tensor,
        condition: Optional[torch.Tensor] = None
    ) -> List[torch.Tensor]:
        """
        Return full trajectory from noise to data.
        
        Useful for visualization and debugging.
        """
        return euler_trajectory(model, z0, condition, self.num_steps)


def euler_solve(
    model: nn.Module,
    z0: torch.Tensor,
    condition: Optional[torch.Tensor] = None,
    num_steps: int = 20
) -> torch.Tensor:
    """
    Euler method (1st order).
    
    z_{t+dt} = z_t + v(z_t, t) * dt
    
    Simple and fast, good for ~20-50 steps.
    """
    z = z0.clone()
    dt = 1.0 / num_steps
    
    model.eval()
    with torch.no_grad():
        for i in range(num_steps):
            t = torch.full((z.shape[0],), i * dt, device=z.device)
            v = model(z, t, condition)
            z = z + v * dt
    
    return z


def euler_solve_reverse(
    model: nn.Module,
    z1: torch.Tensor,
    condition: Optional[torch.Tensor] = None,
    num_steps: int = 20
) -> torch.Tensor:
    """Euler method in reverse (t=1 to t=0)."""
    z = z1.clone()
    dt = 1.0 / num_steps
    
    model.eval()
    with torch.no_grad():
        for i in range(num_steps):
            t = torch.full((z.shape[0],), 1.0 - i * dt, device=z.device)
            v = model(z, t, condition)
            z = z - v * dt
    
    return z


def euler_trajectory(
    model: nn.Module,
    z0: torch.Tensor,
    condition: Optional[torch.Tensor] = None,
    num_steps: int = 20
) -> List[torch.Tensor]:
    """Return full trajectory for visualization."""
    trajectory = [z0.clone()]
    z = z0.clone()
    dt = 1.0 / num_steps
    
    model.eval()
    with torch.no_grad():
        for i in range(num_steps):
            t = torch.full((z.shape[0],), i * dt, device=z.device)
            v = model(z, t, condition)
            z = z + v * dt
            trajectory.append(z.clone())
    
    return trajectory


def midpoint_solve(
    model: nn.Module,
    z0: torch.Tensor,
    condition: Optional[torch.Tensor] = None,
    num_steps: int = 20
) -> torch.Tensor:
    """
    Midpoint method (2nd order / RK2).
    
    More accurate than Euler with same number of steps,
    but requires 2 function evaluations per step.
    """
    z = z0.clone()
    dt = 1.0 / num_steps
    
    model.eval()
    with torch.no_grad():
        for i in range(num_steps):
            t = torch.full((z.shape[0],), i * dt, device=z.device)
            t_mid = torch.full((z.shape[0],), (i + 0.5) * dt, device=z.device)
            
            # Euler step to midpoint
            v1 = model(z, t, condition)
            z_mid = z + v1 * (dt / 2)
            
            # Velocity at midpoint
            v2 = model(z_mid, t_mid, condition)
            
            # Full step using midpoint velocity
            z = z + v2 * dt
    
    return z


def rk4_solve(
    model: nn.Module,
    z0: torch.Tensor,
    condition: Optional[torch.Tensor] = None,
    num_steps: int = 20
) -> torch.Tensor:
    """
    4th order Runge-Kutta (RK4).
    
    Very accurate, allows fewer steps (10-20).
    Requires 4 function evaluations per step.
    """
    z = z0.clone()
    dt = 1.0 / num_steps
    
    model.eval()
    with torch.no_grad():
        for i in range(num_steps):
            t = i * dt
            
            t1 = torch.full((z.shape[0],), t, device=z.device)
            t2 = torch.full((z.shape[0],), t + dt/2, device=z.device)
            t3 = torch.full((z.shape[0],), t + dt/2, device=z.device)
            t4 = torch.full((z.shape[0],), t + dt, device=z.device)
            
            k1 = model(z, t1, condition)
            k2 = model(z + k1 * (dt/2), t2, condition)
            k3 = model(z + k2 * (dt/2), t3, condition)
            k4 = model(z + k3 * dt, t4, condition)
            
            z = z + (k1 + 2*k2 + 2*k3 + k4) * (dt / 6)
    
    return z


def heun_solve(
    model: nn.Module,
    z0: torch.Tensor,
    condition: Optional[torch.Tensor] = None,
    num_steps: int = 20
) -> torch.Tensor:
    """
    Heun's method (improved Euler / RK2 variant).
    
    Uses predictor-corrector approach.
    """
    z = z0.clone()
    dt = 1.0 / num_steps
    
    model.eval()
    with torch.no_grad():
        for i in range(num_steps):
            t = torch.full((z.shape[0],), i * dt, device=z.device)
            t_next = torch.full((z.shape[0],), (i + 1) * dt, device=z.device)
            
            # Predictor (Euler)
            v1 = model(z, t, condition)
            z_pred = z + v1 * dt
            
            # Corrector
            v2 = model(z_pred, t_next, condition)
            
            # Average
            z = z + (v1 + v2) * (dt / 2)
    
    return z


# Utility function for adaptive step size (optional)
def adaptive_solve(
    model: nn.Module,
    z0: torch.Tensor,
    condition: Optional[torch.Tensor] = None,
    tol: float = 1e-3,
    max_steps: int = 100
) -> torch.Tensor:
    """
    Adaptive step size solver using error estimation.
    
    Automatically adjusts step size based on local error.
    More expensive but can be more accurate for difficult problems.
    """
    z = z0.clone()
    t = 0.0
    dt = 1.0 / 20  # Initial step size
    
    model.eval()
    with torch.no_grad():
        steps = 0
        while t < 1.0 and steps < max_steps:
            # Ensure we don't overshoot
            dt = min(dt, 1.0 - t)
            
            t_tensor = torch.full((z.shape[0],), t, device=z.device)
            t_half = torch.full((z.shape[0],), t + dt/2, device=z.device)
            t_full = torch.full((z.shape[0],), t + dt, device=z.device)
            
            # Full step
            v = model(z, t_tensor, condition)
            z_full = z + v * dt
            
            # Two half steps
            v1 = model(z, t_tensor, condition)
            z_half = z + v1 * (dt/2)
            v2 = model(z_half, t_half, condition)
            z_two_half = z_half + v2 * (dt/2)
            
            # Error estimate
            error = (z_two_half - z_full).abs().max().item()
            
            if error < tol:
                # Accept step
                z = z_two_half
                t += dt
                # Try larger step next time
                dt = min(dt * 1.5, 1.0 - t)
            else:
                # Reject step, try smaller
                dt = dt * 0.5
            
            steps += 1
    
    return z
