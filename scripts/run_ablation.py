#!/usr/bin/env python3
"""
Ablation Study Script

Runs experiments comparing different configurations:
1. Baseline (DDPM + ResNet-18 + PointNet) - for reference
2. Flow Matching + ResNet-18 + PointNet
3. Flow Matching + DINOv3 + PointNet
4. Flow Matching + ResNet-18 + Point-MAE
5. Flow Matching + DINOv3 + Point-MAE (Full)

Usage:
    python scripts/run_ablation.py --dataset couch --gpu 0
"""

import argparse
import json
import subprocess
from pathlib import Path
import time


# Ablation configurations
ABLATION_CONFIGS = {
    "flow_resnet_pointnet": {
        "name": "Flow + ResNet-18 + PointNet",
        "encoder_config": {
            "image_encoder": {"type": "resnet18", "freeze": True},
            "point_encoder": {"type": "pointnet", "output_dim": 1024}
        }
    },
    "flow_dinov3_pointnet": {
        "name": "Flow + DINOv3 + PointNet",
        "encoder_config": {
            "image_encoder": {
                "type": "dinov3",
                "model_name": "facebook/dinov3-vits16-pretrain-lvd1689m",
                "freeze": True,
                "output_dim": 384
            },
            "point_encoder": {"type": "pointnet", "output_dim": 1024}
        }
    },
    "flow_resnet_pointmae": {
        "name": "Flow + ResNet-18 + Point-MAE",
        "encoder_config": {
            "image_encoder": {"type": "resnet18", "freeze": True},
            "point_encoder": {
                "type": "point_mae",
                "checkpoint": "pretrained/point_mae_pretrain.pth",
                "freeze": True,
                "output_dim": 384
            }
        }
    },
    "flow_dinov3_pointmae": {
        "name": "Flow + DINOv3 + Point-MAE (Full)",
        "encoder_config": {
            "image_encoder": {
                "type": "dinov3",
                "model_name": "facebook/dinov3-vits16-pretrain-lvd1689m",
                "freeze": True,
                "output_dim": 384
            },
            "point_encoder": {
                "type": "point_mae",
                "checkpoint": "pretrained/point_mae_pretrain.pth",
                "freeze": True,
                "output_dim": 384
            }
        }
    }
}


def create_ablation_config(
    base_config_path: str,
    ablation_name: str,
    output_dir: Path
) -> Path:
    """Create config file for specific ablation."""
    # Load base config
    with open(base_config_path) as f:
        config = json.load(f)
    
    # Apply ablation settings
    ablation = ABLATION_CONFIGS[ablation_name]
    config["experiment_name"] = f"ablation_{ablation_name}"
    config["encoder_config"] = ablation["encoder_config"]
    
    # Save ablation config
    output_path = output_dir / f"{ablation_name}" / "specs.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w') as f:
        json.dump(config, f, indent=2)
    
    return output_path


def run_training(config_path: Path, gpu: int = 0):
    """Run training for one configuration."""
    cmd = [
        "python", "train.py",
        "-c", str(config_path),
        "--gpus", str(gpu)
    ]
    
    print(f"\nRunning: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)


def run_evaluation(config_path: Path, gpu: int = 0):
    """Run evaluation for one configuration."""
    cmd = [
        "python", "test.py",
        "-c", str(config_path),
        "-r", "last",
        "--generate",
        "--num_samples", "100"
    ]
    
    print(f"\nRunning: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)


def main():
    parser = argparse.ArgumentParser(description="Run ablation study")
    parser.add_argument(
        "--dataset",
        type=str,
        default="couch",
        help="Dataset to use (couch, chair, etc.)"
    )
    parser.add_argument(
        "--base_config",
        type=str,
        default="config/stage3_cond/specs.json",
        help="Base config to modify for ablations"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="ablations",
        help="Directory for ablation configs and results"
    )
    parser.add_argument(
        "--gpu",
        type=int,
        default=0,
        help="GPU to use"
    )
    parser.add_argument(
        "--ablations",
        nargs="+",
        default=list(ABLATION_CONFIGS.keys()),
        help="Which ablations to run"
    )
    parser.add_argument(
        "--skip_training",
        action="store_true",
        help="Skip training, only run evaluation"
    )
    
    args = parser.parse_args()
    output_dir = Path(args.output_dir)
    
    results = {}
    
    for ablation_name in args.ablations:
        print(f"\n{'='*60}")
        print(f"Running ablation: {ABLATION_CONFIGS[ablation_name]['name']}")
        print(f"{'='*60}")
        
        # Create config
        config_path = create_ablation_config(
            args.base_config,
            ablation_name,
            output_dir
        )
        
        start_time = time.time()
        
        try:
            # Training
            if not args.skip_training:
                run_training(config_path, args.gpu)
            
            # Evaluation
            run_evaluation(config_path, args.gpu)
            
            elapsed = time.time() - start_time
            results[ablation_name] = {
                "status": "success",
                "time_hours": elapsed / 3600
            }
            
        except Exception as e:
            print(f"Error in {ablation_name}: {e}")
            results[ablation_name] = {
                "status": "failed",
                "error": str(e)
            }
    
    # Save results summary
    summary_path = output_dir / "ablation_results.json"
    with open(summary_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n{'='*60}")
    print("Ablation study complete!")
    print(f"Results saved to {summary_path}")
    print(f"{'='*60}")
    
    # Print summary
    for name, result in results.items():
        status = result["status"]
        if status == "success":
            hours = result["time_hours"]
            print(f"  {ABLATION_CONFIGS[name]['name']}: {hours:.2f} hours")
        else:
            print(f"  {ABLATION_CONFIGS[name]['name']}: FAILED - {result['error']}")


if __name__ == "__main__":
    main()
