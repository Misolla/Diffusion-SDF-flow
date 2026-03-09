#!/usr/bin/env python3
"""
Training Script for Flow-SDF

Supports all three stages of training:
- Stage 1: SDF-VAE
- Stage 2: Flow Matching
- Stage 3: End-to-End

Usage:
    python train.py -c config/stage1_sdf/specs.json
    python train.py -c config/stage2_flow/specs.json
    python train.py -c config/stage3_cond/specs.json -r finetune
"""

import argparse
import json
from pathlib import Path
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor
from pytorch_lightning.loggers import TensorBoardLogger

from models.combined_model import Stage1Module, Stage2Module, FlowSDFModel
from dataloader.sdf_dataset import SDFDataModule
from dataloader.latent_dataset import LatentDataModule
from dataloader.conditional_dataset import ConditionalDataModule


def parse_args():
    parser = argparse.ArgumentParser(description="Train Flow-SDF model")
    
    parser.add_argument(
        "-c", "--config",
        type=str,
        required=True,
        help="Path to config JSON file"
    )
    parser.add_argument(
        "-r", "--resume",
        type=str,
        default=None,
        choices=["last", "best", "finetune"],
        help="Resume training: 'last' or 'best' checkpoint, 'finetune' for stage 3"
    )
    parser.add_argument(
        "-b", "--batch_size",
        type=int,
        default=None,
        help="Override batch size from config"
    )
    parser.add_argument(
        "-w", "--num_workers",
        type=int,
        default=8,
        help="Number of dataloader workers"
    )
    parser.add_argument(
        "--gpus",
        type=int,
        default=1,
        help="Number of GPUs to use"
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Debug mode with reduced dataset"
    )
    
    return parser.parse_args()


def load_config(config_path: str) -> dict:
    """Load configuration from JSON file."""
    with open(config_path, 'r') as f:
        config = json.load(f)
    return config


def get_stage_from_config(config: dict) -> int:
    """Determine training stage from config."""
    name = config.get("experiment_name", "")
    
    if "stage1" in name or "sdf_vae" in name:
        return 1
    elif "stage2" in name or "flow_matching" in name:
        return 2
    elif "stage3" in name or "conditional" in name or "e2e" in name:
        return 3
    else:
        # Guess based on config contents
        if "checkpoints" in config:
            return 3
        elif "flow_transformer" in config.get("model", {}):
            return 2
        else:
            return 1


def setup_stage1(config: dict, args) -> tuple:
    """Setup Stage 1 training."""
    # Model
    model = Stage1Module(config)
    
    # Data
    data_cfg = config["data"]
    batch_size = args.batch_size or config["training"]["batch_size"]
    
    data_module = SDFDataModule(
        data_path=data_cfg["data_path"],
        split_file=data_cfg.get("split_file"),
        batch_size=batch_size,
        num_workers=args.num_workers,
        num_surface_samples=data_cfg["num_surface_samples"],
        num_grid_samples=data_cfg.get("num_grid_samples", 4096),
        surface_ratio=data_cfg.get("surface_ratio", 0.7)
    )
    
    return model, data_module


def setup_stage2(config: dict, args) -> tuple:
    """Setup Stage 2 training."""
    # Model
    model = Stage2Module(config)
    
    # Data
    data_cfg = config["data"]
    batch_size = args.batch_size or config["training"]["batch_size"]
    
    data_module = LatentDataModule(
        latent_path=data_cfg["latent_path"],
        split_file=data_cfg.get("split_file"),
        batch_size=batch_size,
        num_workers=args.num_workers
    )
    
    return model, data_module


def setup_stage3(config: dict, args, finetune: bool = False) -> tuple:
    """Setup Stage 3 training."""
    # Model
    model = FlowSDFModel(config)
    
    # Load pretrained weights if finetuning
    if finetune:
        ckpts = config.get("checkpoints", {})
        if "stage1_checkpoint" in ckpts:
            model.load_stage1_weights(ckpts["stage1_checkpoint"])
        if "stage2_checkpoint" in ckpts:
            model.load_stage2_weights(ckpts["stage2_checkpoint"])
    
    # Data
    data_cfg = config["data"]
    batch_size = args.batch_size or config["training"]["batch_size"]
    
    data_module = ConditionalDataModule(
        data_path=data_cfg["data_path"],
        split_file=data_cfg.get("split_file"),
        batch_size=batch_size,
        num_workers=args.num_workers,
        num_surface_samples=data_cfg.get("num_surface_samples", 16384),
        partial_pc_size=data_cfg.get("partial_pc_size", 512),
        crop_ratio=data_cfg.get("crop_ratio", 0.5)
    )
    
    return model, data_module


def main():
    args = parse_args()
    
    # Load config
    config = load_config(args.config)
    config_dir = Path(args.config).parent
    
    # Determine stage
    stage = get_stage_from_config(config)
    print(f"Training Stage {stage}: {config.get('experiment_name', 'unknown')}")
    
    # Setup model and data
    finetune = args.resume == "finetune"
    
    if stage == 1:
        model, data_module = setup_stage1(config, args)
    elif stage == 2:
        model, data_module = setup_stage2(config, args)
    else:
        model, data_module = setup_stage3(config, args, finetune=finetune)
    
    # Callbacks
    checkpoint_dir = config_dir / "checkpoints"
    checkpoint_dir.mkdir(exist_ok=True)
    
    callbacks = [
        ModelCheckpoint(
            dirpath=str(checkpoint_dir),
            filename="{epoch}-{val_loss:.4f}",
            save_top_k=config["logging"].get("save_top_k", 3),
            monitor="val/sdf_loss" if stage != 2 else "val/flow_loss",
            mode="min",
            save_last=True
        ),
        LearningRateMonitor(logging_interval="step")
    ]
    
    # Logger
    logger = TensorBoardLogger(
        save_dir="tensorboard_logs",
        name=config.get("experiment_name", "flow_sdf")
    )
    
    # Trainer
    trainer = pl.Trainer(
        max_epochs=config["training"]["epochs"],
        accelerator="gpu" if args.gpus > 0 else "cpu",
        devices=args.gpus if args.gpus > 0 else "auto",
        callbacks=callbacks,
        logger=logger,
        log_every_n_steps=config["logging"].get("log_every_n_steps", 50),
        val_check_interval=config["logging"].get("val_check_interval", 0.25),
        gradient_clip_val=1.0,
        precision="16-mixed" if args.gpus > 0 else 32,
        fast_dev_run=args.debug
    )
    
    # Resume checkpoint
    ckpt_path = None
    if args.resume == "last":
        ckpt_path = checkpoint_dir / "last.ckpt"
        if not ckpt_path.exists():
            ckpt_path = None
    elif args.resume == "best":
        # Find best checkpoint
        ckpts = list(checkpoint_dir.glob("epoch-*.ckpt"))
        if ckpts:
            ckpt_path = sorted(ckpts)[-1]
    
    # Train
    trainer.fit(
        model,
        train_dataloaders=data_module.train_dataloader(),
        val_dataloaders=data_module.val_dataloader(),
        ckpt_path=str(ckpt_path) if ckpt_path else None
    )
    
    print(f"Training complete. Checkpoints saved to {checkpoint_dir}")


if __name__ == "__main__":
    main()
