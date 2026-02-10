# 3DGS to Voxel OpenUSD

Convert 3D Gaussian Splatting (3DGS) or PLY point clouds to OpenUSD with GPU-instanced voxel rendering.

## Installation

```bash
pip install numpy Pillow usd-core
```

## Quick Start

```bash
# GUI mode
python gui.py

# CLI mode
python pipeline.py input.ply output.usdc --resolution 0.1
```

## Pipeline

```
PLY/3DGS → Voxelize → PointInstancer → USDC
```

### Core Concept: USD PointInstancer

Instead of creating millions of individual meshes, we use USD's native **PointInstancer** to instance a single cube prototype with per-color materials.

| Approach | Draw Calls | GPU Efficiency |
|----------|------------|----------------|
| Individual Meshes | N | Poor |
| Merged Mesh | 1 | Medium |
| **PointInstancer** | ~K colors | **Excellent** |

### Output Structure

```
VoxelScene/
├── Materials/          # One PBR material per unique color
│   ├── Mat_0          # diffuseColor = (r, g, b)
│   ├── Mat_1
│   └── ...
├── Prototypes/         # Shape templates (invisible)
│   ├── Shape_0        # Cube/Sphere/Cross
│   └── ...
└── VoxelInstancer      # PointInstancer
    ├── protoIndices[]  # Color index per voxel
    ├── positions[]     # World position
    └── scales[]        # Voxel size
```

**No textures** - Pure vertex color via materials for cleaner, faster loading.

## Features

- **3DGS Support**: Extracts colors from spherical harmonics
- **GPU Instancing**: Handles 1M+ voxels efficiently
- **Multiple Shapes**: Cube, sphere, cross prototypes
- **USDC Binary**: Compact file size, fast loading
- **Unreal Engine 5**: Auto coordinate transform (Z-up → Y-up, 100x scale)

## CLI Options

```bash
python pipeline.py input.ply output.usdc [options]

Options:
  --resolution FLOAT      Voxel size (default: 0.1)
  --shape SHAPE           cube, sphere, cross (default: cube)
  --color-quantize INT    Reduce unique colors (default: 64)
  --minecraft             Enable color smoothing
```

## Modules

| File | Description |
|------|-------------|
| `pipeline.py` | Main entry point |
| `gui.py` | GUI interface |
| `ply_loader.py` | PLY/3DGS file parsing |
| `voxelizer.py` | Point cloud → voxel grid |
| `usd_instancer.py` | PointInstancer export |

## License

MIT
