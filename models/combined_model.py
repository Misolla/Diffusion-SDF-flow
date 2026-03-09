"""
Combined Model - Main PyTorch Lightning Module

Integrates all components for training and inference:
- Stage 1: SDF-VAE (PointNet + VAE + SDF Decoder)
- Stage 2: Flow Matching
- Stage 3: End-to-end with conditioning

This is the main entry point for training.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
from typing import Dict, Optional, Any, Tuple
import json
from pathlib import Path

from .sdf.pointnet_triplane import PointNetTriplane, interpolate_plane_features
from .sdf.vae import ConvVAE
from .sdf.sdf_decoder import SDFDecoder
from .flow.flow_matching import ConditionalFlowMatching
from .flow.flow_transformer import FlowTransformer
from .flow.ode_solver import ODESolver
from .encoders.registry import get_encoder_from_config


class Stage1Module(pl.LightningModule):
    """
    Stage 1: SDF-VAE Training
    
    Learns to compress 3D shapes into latent vectors and
    decode them back to SDF values.
    """
    
    def __init__(self, config: dict):
        super().__init__()
        self.save_hyperparameters()
        self.config = config
        
        # Build models
        pointnet_cfg = config['model']['pointnet']
        vae_cfg = config['model']['vae']
        sdf_cfg = config['model']['sdf_decoder']
        
        self.pointnet = PointNetTriplane(
            input_dim=pointnet_cfg['input_dim'],
            hidden_dims=pointnet_cfg['hidden_dims'],
            plane_resolution=pointnet_cfg['plane_resolution'],
            plane_features=pointnet_cfg['plane_features']
        )
        
        self.vae = ConvVAE(
            input_channels=pointnet_cfg['plane_features'],
            latent_dim=vae_cfg['latent_dim'],
            hidden_channels=vae_cfg['hidden_channels'],
            kl_weight=vae_cfg['kl_weight']
        )
        
        self.sdf_decoder = SDFDecoder(
            latent_dim=sdf_cfg['latent_dim'],
            hidden_dim=sdf_cfg['hidden_dim'],
            num_layers=sdf_cfg['num_layers'],
            skip_connections=sdf_cfg['skip_connections']
        )
    
    def forward(
        self,
        point_cloud: torch.Tensor,
        query_points: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict]:
        """
        Forward pass for SDF prediction.
        
        Args:
            point_cloud: (B, N, 3) input point cloud
            query_points: (B, M, 3) query coordinates
        
        Returns:
            sdf_pred: (B, M, 1) predicted SDF values
            vae_output: dict with latent info
        """
        # Encode to tri-plane
        planes, _ = self.pointnet(point_cloud)
        
        # VAE encoding
        vae_output = self.vae(planes, return_all=True)
        
        # Reconstruct planes from latent
        planes_recon = vae_output['planes_recon']
        B, C_total, H, W = planes_recon.shape
        C = C_total // 3
        planes_recon = planes_recon.view(B, C, H, W, 3)
        
        # Interpolate features at query points
        latent_features = interpolate_plane_features(planes_recon, query_points)
        
        # Predict SDF
        sdf_pred = self.sdf_decoder(query_points, latent_features)
        
        return sdf_pred, vae_output
    
    def training_step(self, batch: Dict, batch_idx: int) -> torch.Tensor:
        point_cloud = batch['point_cloud']
        query_points = batch['query_points']
        sdf_gt = batch['sdf']
        
        # Forward pass
        sdf_pred, vae_output = self(point_cloud, query_points)
        
        # SDF loss (L1)
        sdf_loss = F.l1_loss(sdf_pred.squeeze(-1), sdf_gt)
        
        # KL loss
        kl_loss = self.vae.compute_kl_loss(
            vae_output['mu'], vae_output['logvar']
        )
        
        # Total loss
        loss = sdf_loss + kl_loss
        
        # Logging
        self.log('train/sdf_loss', sdf_loss, prog_bar=True)
        self.log('train/kl_loss', kl_loss)
        self.log('train/total_loss', loss)
        
        return loss
    
    def validation_step(self, batch: Dict, batch_idx: int) -> torch.Tensor:
        point_cloud = batch['point_cloud']
        query_points = batch['query_points']
        sdf_gt = batch['sdf']
        
        sdf_pred, vae_output = self(point_cloud, query_points)
        sdf_loss = F.l1_loss(sdf_pred.squeeze(-1), sdf_gt)
        kl_loss = self.vae.compute_kl_loss(
            vae_output['mu'], vae_output['logvar']
        )
        
        self.log('val/sdf_loss', sdf_loss, prog_bar=True)
        self.log('val/kl_loss', kl_loss)
        
        return sdf_loss
    
    def extract_latent(self, point_cloud: torch.Tensor) -> torch.Tensor:
        """Extract latent vector from point cloud."""
        planes, _ = self.pointnet(point_cloud)
        mu, _ = self.vae.encode(planes)
        return mu
    
    def configure_optimizers(self):
        cfg = self.config['training']
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=cfg['learning_rate'],
            weight_decay=cfg['weight_decay']
        )
        
        scheduler_cfg = cfg.get('lr_scheduler', {})
        if scheduler_cfg.get('type') == 'cosine':
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=cfg['epochs'],
                eta_min=cfg['learning_rate'] * 0.01
            )
            return [optimizer], [scheduler]
        
        return optimizer


class Stage2Module(pl.LightningModule):
    """
    Stage 2: Flow Matching Training
    
    Learns to generate latent vectors using Conditional Flow Matching.
    """
    
    def __init__(self, config: dict):
        super().__init__()
        self.save_hyperparameters()
        self.config = config
        
        # Build flow model
        flow_cfg = config['model']['flow_transformer']
        
        self.flow_transformer = FlowTransformer(
            latent_dim=flow_cfg['latent_dim'],
            hidden_dim=flow_cfg['hidden_dim'],
            num_blocks=flow_cfg['num_blocks'],
            num_heads=flow_cfg['num_heads'],
            dropout=flow_cfg['dropout'],
            time_embed_dim=flow_cfg['time_embed_dim'],
            condition_dim=flow_cfg.get('condition_dim', None)
        )
        
        self.flow_matching = ConditionalFlowMatching(
            sigma_min=config['model']['flow_matching'].get('sigma_min', 0.001)
        )
        
        self.ode_solver = ODESolver(
            num_steps=config['inference']['num_steps'],
            solver_type=config['inference']['solver']
        )
    
    def forward(
        self,
        z: torch.Tensor,
        condition: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Generate latent from noise."""
        noise = torch.randn_like(z)
        return self.ode_solver.solve(
            self.flow_transformer, noise, condition
        )
    
    def training_step(self, batch: Dict, batch_idx: int) -> torch.Tensor:
        z = batch['latent']
        
        # Flow matching loss
        loss = self.flow_matching.loss(self.flow_transformer, z)
        
        self.log('train/flow_loss', loss, prog_bar=True)
        
        return loss
    
    def validation_step(self, batch: Dict, batch_idx: int) -> torch.Tensor:
        z = batch['latent']
        loss = self.flow_matching.loss(self.flow_transformer, z)
        self.log('val/flow_loss', loss, prog_bar=True)
        return loss
    
    def generate(
        self,
        num_samples: int,
        condition: Optional[torch.Tensor] = None,
        device: torch.device = None
    ) -> torch.Tensor:
        """Generate new latent vectors."""
        if device is None:
            device = next(self.parameters()).device
        
        latent_dim = self.config['model']['flow_transformer']['latent_dim']
        noise = torch.randn(num_samples, latent_dim, device=device)
        
        return self.ode_solver.solve(
            self.flow_transformer, noise, condition
        )
    
    def configure_optimizers(self):
        cfg = self.config['training']
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=cfg['learning_rate'],
            weight_decay=cfg['weight_decay']
        )
        
        scheduler_cfg = cfg.get('lr_scheduler', {})
        if scheduler_cfg.get('type') == 'cosine':
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=cfg['epochs'],
                eta_min=cfg['learning_rate'] * 0.01
            )
            return [optimizer], [scheduler]
        
        return optimizer


class FlowSDFModel(pl.LightningModule):
    """
    Full Flow-SDF Model for Stage 3 End-to-End Training
    
    Combines:
    - SDF-VAE from Stage 1
    - Flow Matching from Stage 2
    - Conditioning encoders (DINOv3, Point-MAE)
    """
    
    def __init__(self, config: dict):
        super().__init__()
        self.save_hyperparameters()
        self.config = config
        
        # Build SDF components
        pointnet_cfg = config['model']['pointnet']
        vae_cfg = config['model']['vae']
        sdf_cfg = config['model']['sdf_decoder']
        
        self.pointnet = PointNetTriplane(
            input_dim=pointnet_cfg['input_dim'],
            hidden_dims=pointnet_cfg['hidden_dims'],
            plane_resolution=pointnet_cfg['plane_resolution'],
            plane_features=pointnet_cfg['plane_features']
        )
        
        self.vae = ConvVAE(
            input_channels=pointnet_cfg['plane_features'],
            latent_dim=vae_cfg['latent_dim'],
            hidden_channels=vae_cfg['hidden_channels'],
            kl_weight=vae_cfg['kl_weight']
        )
        
        self.sdf_decoder = SDFDecoder(
            latent_dim=sdf_cfg['latent_dim'],
            hidden_dim=sdf_cfg['hidden_dim'],
            num_layers=sdf_cfg['num_layers'],
            skip_connections=sdf_cfg['skip_connections']
        )
        
        # Build Flow components
        flow_cfg = config['model']['flow_transformer']
        
        self.flow_transformer = FlowTransformer(
            latent_dim=flow_cfg['latent_dim'],
            hidden_dim=flow_cfg['hidden_dim'],
            num_blocks=flow_cfg['num_blocks'],
            num_heads=flow_cfg['num_heads'],
            dropout=flow_cfg['dropout'],
            time_embed_dim=flow_cfg['time_embed_dim'],
            condition_dim=flow_cfg.get('condition_dim', None)
        )
        
        self.flow_matching = ConditionalFlowMatching()
        self.ode_solver = ODESolver(
            num_steps=config['inference']['num_steps'],
            solver_type=config['inference']['solver']
        )
        
        # Build conditioning encoders
        encoder_cfg = config.get('encoder_config', {})
        
        self.image_encoder = None
        self.point_encoder = None
        
        if 'image_encoder' in encoder_cfg:
            self.image_encoder = get_encoder_from_config(
                encoder_cfg['image_encoder']
            )
        
        if 'point_encoder' in encoder_cfg:
            self.point_encoder = get_encoder_from_config(
                encoder_cfg['point_encoder']
            )
        
        # Condition projection
        cond_cfg = config.get('conditioning', {})
        if cond_cfg.get('enabled', False):
            cond_input_dim = encoder_cfg.get('point_encoder', {}).get('output_dim', 384)
            self.condition_proj = nn.Linear(
                cond_input_dim,
                flow_cfg.get('condition_dim', 384)
            )
        
        # Loss weights
        loss_cfg = config['training'].get('loss_weights', {})
        self.sdf_weight = loss_cfg.get('sdf_loss', 1.0)
        self.flow_weight = loss_cfg.get('flow_loss', 1.0)
        self.gen_sdf_weight = loss_cfg.get('generated_sdf_loss', 0.5)
        
        # Classifier-free guidance
        cfg_config = config.get('conditioning', {}).get('classifier_free_guidance', {})
        self.cfg_enabled = cfg_config.get('enabled', False)
        self.cfg_dropout = cfg_config.get('dropout_prob', 0.2)
        self.cfg_scale = cfg_config.get('guidance_scale', 2.0)
    
    def encode_condition(
        self,
        partial_pc: Optional[torch.Tensor] = None,
        image: Optional[torch.Tensor] = None
    ) -> Optional[torch.Tensor]:
        """Encode conditioning inputs."""
        conditions = []
        
        if partial_pc is not None and self.point_encoder is not None:
            pc_feat = self.point_encoder.encode(partial_pc)
            conditions.append(pc_feat)
        
        if image is not None and self.image_encoder is not None:
            img_feat = self.image_encoder.encode(image)
            conditions.append(img_feat)
        
        if len(conditions) == 0:
            return None
        
        # Combine conditions
        if len(conditions) == 1:
            cond = conditions[0]
        else:
            cond = torch.cat(conditions, dim=1)
        
        # Project to condition dimension
        if hasattr(self, 'condition_proj'):
            cond = self.condition_proj(cond)
        
        return cond
    
    def forward_sdf(
        self,
        point_cloud: torch.Tensor,
        query_points: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass for SDF reconstruction."""
        planes, _ = self.pointnet(point_cloud)
        vae_output = self.vae(planes, return_all=True)
        
        planes_recon = vae_output['planes_recon']
        B, C_total, H, W = planes_recon.shape
        C = C_total // 3
        planes_recon = planes_recon.view(B, C, H, W, 3)
        
        latent_features = interpolate_plane_features(planes_recon, query_points)
        sdf_pred = self.sdf_decoder(query_points, latent_features)
        
        return sdf_pred, vae_output['z']
    
    def forward_generate(
        self,
        query_points: torch.Tensor,
        condition: Optional[torch.Tensor] = None,
        num_samples: int = 1
    ) -> torch.Tensor:
        """Generate SDF values from noise."""
        device = query_points.device
        latent_dim = self.config['model']['flow_transformer']['latent_dim']
        
        # Generate latent
        noise = torch.randn(num_samples, latent_dim, device=device)
        z_gen = self.ode_solver.solve(
            self.flow_transformer, noise, condition
        )
        
        # Decode to planes
        planes_recon = self.vae.decode(z_gen)
        B, C_total, H, W = planes_recon.shape
        C = C_total // 3
        planes_recon = planes_recon.view(B, C, H, W, 3)
        
        # Interpolate and predict SDF
        latent_features = interpolate_plane_features(planes_recon, query_points)
        sdf_pred = self.sdf_decoder(query_points, latent_features)
        
        return sdf_pred
    
    def training_step(self, batch: Dict, batch_idx: int) -> torch.Tensor:
        full_pc = batch['full_pc']
        partial_pc = batch['partial_pc']
        query_points = batch['query_points']
        sdf_gt = batch['sdf']
        
        # SDF reconstruction loss
        sdf_pred, z = self.forward_sdf(full_pc, query_points)
        sdf_loss = F.l1_loss(sdf_pred.squeeze(-1), sdf_gt)
        
        # KL loss
        planes, _ = self.pointnet(full_pc)
        vae_output = self.vae(planes, return_all=False)
        kl_loss = self.vae.compute_kl_loss(
            vae_output['mu'], vae_output['logvar']
        )
        
        # Encode condition
        condition = self.encode_condition(partial_pc=partial_pc)
        
        # Apply classifier-free guidance dropout
        if self.cfg_enabled and self.training:
            mask = torch.rand(condition.shape[0]) < self.cfg_dropout
            condition[mask] = 0
        
        # Flow matching loss
        flow_loss = self.flow_matching.loss(
            self.flow_transformer, z, condition
        )
        
        # Generated SDF loss (end-to-end)
        z_gen = self.ode_solver.solve(
            self.flow_transformer,
            torch.randn_like(z),
            condition
        )
        
        planes_gen = self.vae.decode(z_gen)
        B, C_total, H, W = planes_gen.shape
        C = C_total // 3
        planes_gen = planes_gen.view(B, C, H, W, 3)
        
        latent_features_gen = interpolate_plane_features(planes_gen, query_points)
        sdf_gen = self.sdf_decoder(query_points, latent_features_gen)
        gen_sdf_loss = F.l1_loss(sdf_gen.squeeze(-1), sdf_gt)
        
        # Total loss
        loss = (
            self.sdf_weight * sdf_loss +
            kl_loss +
            self.flow_weight * flow_loss +
            self.gen_sdf_weight * gen_sdf_loss
        )
        
        # Logging
        self.log('train/sdf_loss', sdf_loss, prog_bar=True)
        self.log('train/kl_loss', kl_loss)
        self.log('train/flow_loss', flow_loss, prog_bar=True)
        self.log('train/gen_sdf_loss', gen_sdf_loss)
        self.log('train/total_loss', loss)
        
        return loss
    
    def validation_step(self, batch: Dict, batch_idx: int) -> torch.Tensor:
        full_pc = batch['full_pc']
        partial_pc = batch['partial_pc']
        query_points = batch['query_points']
        sdf_gt = batch['sdf']
        
        sdf_pred, _ = self.forward_sdf(full_pc, query_points)
        sdf_loss = F.l1_loss(sdf_pred.squeeze(-1), sdf_gt)
        
        condition = self.encode_condition(partial_pc=partial_pc)
        
        self.log('val/sdf_loss', sdf_loss, prog_bar=True)
        
        return sdf_loss
    
    def configure_optimizers(self):
        cfg = self.config['training']
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=cfg['learning_rate'],
            weight_decay=cfg['weight_decay']
        )
        
        scheduler_cfg = cfg.get('lr_scheduler', {})
        if scheduler_cfg.get('type') == 'cosine':
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=cfg['epochs'],
                eta_min=cfg['learning_rate'] * 0.01
            )
            return [optimizer], [scheduler]
        
        return optimizer
    
    def load_stage1_weights(self, checkpoint_path: str):
        """Load Stage 1 weights."""
        state_dict = torch.load(checkpoint_path, map_location='cpu')
        if 'state_dict' in state_dict:
            state_dict = state_dict['state_dict']
        
        # Load pointnet, vae, sdf_decoder
        self.pointnet.load_state_dict(
            {k.replace('pointnet.', ''): v for k, v in state_dict.items()
             if k.startswith('pointnet.')}
        )
        self.vae.load_state_dict(
            {k.replace('vae.', ''): v for k, v in state_dict.items()
             if k.startswith('vae.')}
        )
        self.sdf_decoder.load_state_dict(
            {k.replace('sdf_decoder.', ''): v for k, v in state_dict.items()
             if k.startswith('sdf_decoder.')}
        )
        print(f"Loaded Stage 1 weights from {checkpoint_path}")
    
    def load_stage2_weights(self, checkpoint_path: str):
        """Load Stage 2 weights."""
        state_dict = torch.load(checkpoint_path, map_location='cpu')
        if 'state_dict' in state_dict:
            state_dict = state_dict['state_dict']
        
        self.flow_transformer.load_state_dict(
            {k.replace('flow_transformer.', ''): v for k, v in state_dict.items()
             if k.startswith('flow_transformer.')}
        )
        print(f"Loaded Stage 2 weights from {checkpoint_path}")
