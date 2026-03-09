# Flow-SDF: Fast 3D Shape Generation with Flow Matching

This project implements a fast 3D shape generation system using Flow Matching instead of DDPM, with modern pretrained encoders (DINOv3 for images, Point-MAE for point clouds).

## Key Improvements over Diffusion-SDF

| Component | Original Paper | This Project |
|-----------|---------------|--------------|
| Generative Model | DDPM (1000 steps) | **Flow Matching (20 steps)** |
| Image Conditioning | ResNet-18 | **DINOv3** |
| Point Cloud Conditioning | PointNet (from scratch) | **Point-MAE** |
| Inference Speed | ~10-15 sec/shape | **~0.2-0.3 sec/shape** |

## Installation

```bash
conda env create -f environment.yml
conda activate flow-sdf
```

## Project Structure

```
Diffusion-SDF-flow/
├── config/                 # Training configurations
├── models/
│   ├── encoders/          # Modular encoder system (DINOv3, Point-MAE, etc.)
│   ├── flow/              # Flow Matching components
│   └── sdf/               # SDF-VAE components
├── dataloader/            # Dataset loaders
├── utils/                 # Utilities (mesh, visualization)
├── metrics/               # Evaluation metrics
├── train.py               # Training script
└── test.py                # Testing/inference script
```

## Training

### Stage 1: Train SDF-VAE
```bash
python train.py -c config/stage1_sdf/specs.json
```

### Stage 2: Train Flow Matching
```bash
python train.py -c config/stage2_flow/specs.json
```

### Stage 3: End-to-End Fine-tuning
```bash
python train.py -c config/stage3_cond/specs.json
```

## Inference

```bash
python test.py -c config/stage3_cond/specs.json --checkpoint path/to/checkpoint.ckpt
```

## Swapping Encoders

The encoder system is modular. To swap encoders, simply change the config:

```json
{
    "encoder_config": {
        "image_encoder": {
            "type": "dinov3"  // or "resnet18", "clip"
        },
        "point_encoder": {
            "type": "point_mae"  // or "pointnet", "point_bert"
        }
    }
}
```

## References

- [Diffusion-SDF](https://github.com/princeton-computational-imaging/Diffusion-SDF) - Original paper
- [DINOv3](https://ai.meta.com/research/dinov3/) - Image encoder
- [Point-MAE](https://github.com/Pang-Yatian/Point-MAE) - Point cloud encoder
- [Flow Matching](https://github.com/facebookresearch/flow_matching) - Generative model
