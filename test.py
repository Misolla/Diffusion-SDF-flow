#!/usr/bin/env python3
"""
Testing / Inference Script for Flow-SDF

Supports:
- Stage 1: Extract latent vectors and reconstruct shapes
- Stage 2+3: Generate new shapes from noise
- Conditional completion from partial point clouds

Usage:
    # Extract latents after Stage 1
    python test.py -c config/stage1_sdf/specs.json -r last --extract_latents
    
    # Generate shapes after Stage 2/3
    python test.py -c config/stage3_cond/specs.json -r last --generate
"""

import argparse
import json
from pathlib import Path
import torch
import numpy as np
from tqdm import tqdm

from models.combined_model import Stage1Module, Stage2Module, FlowSDFModel
from dataloader.sdf_dataset import SDFDataset
from dataloader.conditional_dataset import ConditionalDataset
from utils.mesh_utils import extract_mesh_marching_cubes, save_mesh
from metrics.evaluation import compute_chamfer_distance


def parse_args():
    parser = argparse.ArgumentParser(description="Test Flow-SDF model")
    
    parser.add_argument(
        "-c", "--config",
        type=str,
        required=True,
        help="Path to config JSON file"
    )
    parser.add_argument(
        "-r", "--checkpoint",
        type=str,
        default="last",
        help="Checkpoint to load: 'last', 'best', or path"
    )
    parser.add_argument(
        "--extract_latents",
        action="store_true",
        help="Extract and save latent vectors (Stage 1)"
    )
    parser.add_argument(
        "--generate",
        action="store_true",
        help="Generate shapes from noise"
    )
    parser.add_argument(
        "--reconstruct",
        action="store_true",
        help="Reconstruct shapes from dataset"
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=10,
        help="Number of samples to generate"
    )
    parser.add_argument(
        "--resolution",
        type=int,
        default=128,
        help="Resolution for marching cubes"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Output directory for results"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu"
    )
    
    return parser.parse_args()


def load_config(config_path: str) -> dict:
    with open(config_path, 'r') as f:
        return json.load(f)


def find_checkpoint(config_dir: Path, checkpoint: str) -> Path:
    """Find checkpoint file."""
    ckpt_dir = config_dir / "checkpoints"
    
    if checkpoint == "last":
        ckpt_path = ckpt_dir / "last.ckpt"
    elif checkpoint == "best":
        ckpts = list(ckpt_dir.glob("epoch-*.ckpt"))
        if ckpts:
            ckpt_path = sorted(ckpts)[-1]
        else:
            ckpt_path = ckpt_dir / "last.ckpt"
    else:
        ckpt_path = Path(checkpoint)
    
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    
    return ckpt_path


def extract_latents(model, config, output_dir, device):
    """Extract latent vectors from Stage 1 model."""
    print("Extracting latent vectors...")
    
    # Load dataset
    data_cfg = config["data"]
    dataset = SDFDataset(
        data_path=data_cfg["data_path"],
        split_file=data_cfg.get("split_file"),
        split="train"
    )
    
    # Create output directory
    latent_dir = output_dir / "modulations"
    latent_dir.mkdir(exist_ok=True)
    
    # Track chamfer distances
    chamfer_scores = []
    
    model.eval()
    with torch.no_grad():
        for idx in tqdm(range(len(dataset))):
            batch = dataset[idx]
            
            # Move to device
            point_cloud = batch['point_cloud'].unsqueeze(0).to(device)
            query_points = batch['query_points'].unsqueeze(0).to(device)
            sdf_gt = batch['sdf'].to(device)
            
            # Extract latent
            latent = model.extract_latent(point_cloud)
            
            # Save latent
            latent_np = latent.cpu().numpy().squeeze()
            np.savetxt(latent_dir / f"{idx:06d}.txt", latent_np)
            
            # Compute reconstruction quality
            sdf_pred, _ = model(point_cloud, query_points)
            sdf_pred = sdf_pred.squeeze()
            
            # Simple L1 error as proxy for quality
            error = (sdf_pred.cpu() - sdf_gt).abs().mean().item()
            chamfer_scores.append({"name": f"{idx:06d}", "error": error})
    
    # Save error log
    import pandas as pd
    df = pd.DataFrame(chamfer_scores)
    df.to_csv(latent_dir / "errors.csv", index=False)
    
    print(f"Saved {len(dataset)} latent vectors to {latent_dir}")
    print(f"Mean reconstruction error: {df['error'].mean():.6f}")


def generate_shapes(model, config, output_dir, num_samples, resolution, device):
    """Generate shapes from noise."""
    print(f"Generating {num_samples} shapes...")
    
    # Create output directory
    recon_dir = output_dir / "generated"
    recon_dir.mkdir(exist_ok=True)
    
    model.eval()
    with torch.no_grad():
        for i in tqdm(range(num_samples)):
            # Generate latent from noise
            if hasattr(model, 'generate'):
                latent = model.generate(1, device=device)
            else:
                # For Stage2Module or FlowSDFModel
                latent_dim = config['model']['flow_transformer']['latent_dim']
                noise = torch.randn(1, latent_dim, device=device)
                latent = model.ode_solver.solve(
                    model.flow_transformer, noise, None
                )
            
            # Decode to SDF and extract mesh
            mesh = extract_mesh_marching_cubes(
                lambda pts: model_forward_sdf(model, latent, pts, device),
                resolution=resolution,
                device=device
            )
            
            if mesh is not None:
                save_mesh(mesh, recon_dir / f"generated_{i:04d}.ply")
    
    print(f"Saved generated meshes to {recon_dir}")


def model_forward_sdf(model, latent, query_points, device):
    """Helper to query SDF from latent."""
    query_points = query_points.to(device)
    
    if hasattr(model, 'vae') and hasattr(model, 'sdf_decoder'):
        # Full model with VAE decoder
        planes = model.vae.decode(latent)
        B, C_total, H, W = planes.shape
        C = C_total // 3
        planes = planes.view(B, C, H, W, 3)
        
        from models.sdf.pointnet_triplane import interpolate_plane_features
        features = interpolate_plane_features(planes, query_points)
        sdf = model.sdf_decoder(query_points, features)
        return sdf.squeeze(-1)
    else:
        raise NotImplementedError("Model does not support direct SDF query")


def main():
    args = parse_args()
    
    # Load config
    config = load_config(args.config)
    config_dir = Path(args.config).parent
    
    # Output directory
    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        output_dir = config_dir / "results"
    output_dir.mkdir(exist_ok=True)
    
    # Find checkpoint
    ckpt_path = find_checkpoint(config_dir, args.checkpoint)
    print(f"Loading checkpoint: {ckpt_path}")
    
    # Determine model type and load
    name = config.get("experiment_name", "")
    
    if "stage1" in name or "sdf_vae" in name:
        model = Stage1Module.load_from_checkpoint(ckpt_path, config=config)
    elif "stage2" in name or "flow_matching" in name:
        model = Stage2Module.load_from_checkpoint(ckpt_path, config=config)
    else:
        model = FlowSDFModel.load_from_checkpoint(ckpt_path, config=config)
    
    model = model.to(args.device)
    model.eval()
    
    # Run requested operation
    if args.extract_latents:
        extract_latents(model, config, output_dir, args.device)
    
    if args.generate:
        generate_shapes(
            model, config, output_dir,
            args.num_samples, args.resolution, args.device
        )
    
    if args.reconstruct:
        print("Reconstruction mode not fully implemented yet")
    
    print("Done!")


if __name__ == "__main__":
    main()
