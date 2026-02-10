"""
Voxelizer - Convert Point Cloud to Voxel Grid
"""

import numpy as np
from typing import Dict, Tuple, Optional
from dataclasses import dataclass, field

from ply_loader import PointCloud, estimate_colors_from_sh


@dataclass
class VoxelGrid:
    """Voxel grid data"""
    voxels: Dict[Tuple[int, int, int], Tuple[int, int, int]] = field(default_factory=dict)
    resolution: float = 0.1
    origin: np.ndarray = field(default_factory=lambda: np.zeros(3))
    grid_size: Tuple[int, int, int] = (0, 0, 0)

    def add_voxel(self, pos: Tuple[int, int, int], color: Tuple[int, int, int]):
        self.voxels[pos] = color

    def get_color(self, pos: Tuple[int, int, int]) -> Optional[Tuple[int, int, int]]:
        return self.voxels.get(pos)


def quantize_color(color: np.ndarray, levels: int = 16) -> Tuple[int, int, int]:
    """Quantize color to reduce unique colors for better greedy meshing"""
    step = 256 // levels
    quantized = (color // step) * step + step // 2
    return tuple(np.clip(quantized, 0, 255).astype(int))


def apply_minecraft_color_continuity(
    voxel_data: Dict[Tuple[int, int, int], dict],
    passes: int = 2,
    neighbor_weight: float = 0.3
) -> Dict[Tuple[int, int, int], dict]:
    """
    Apply Minecraft-style color continuity - smooth colors spatially so
    adjacent voxels have more similar colors, creating coherent color regions.

    Args:
        voxel_data: Dict of (x,y,z) -> {'color_sum': np.array, 'count': int}
        passes: Number of smoothing passes
        neighbor_weight: How much neighbors influence color (0-1)

    Returns:
        Updated voxel_data with smoothed colors
    """
    if not voxel_data:
        return voxel_data

    # Direction offsets for 6-connected neighbors
    directions = [
        (1, 0, 0), (-1, 0, 0),
        (0, 1, 0), (0, -1, 0),
        (0, 0, 1), (0, 0, -1)
    ]

    positions = set(voxel_data.keys())

    for _ in range(passes):
        new_colors = {}

        for pos in positions:
            # Get current voxel's average color
            data = voxel_data[pos]
            current_color = data['color_sum'] / data['count']

            # Collect neighbor colors
            neighbor_colors = []
            for dx, dy, dz in directions:
                neighbor_pos = (pos[0] + dx, pos[1] + dy, pos[2] + dz)
                if neighbor_pos in voxel_data:
                    n_data = voxel_data[neighbor_pos]
                    neighbor_colors.append(n_data['color_sum'] / n_data['count'])

            # Blend with neighbors
            if neighbor_colors:
                avg_neighbor = np.mean(neighbor_colors, axis=0)
                blended = current_color * (1 - neighbor_weight) + avg_neighbor * neighbor_weight
                new_colors[pos] = blended
            else:
                new_colors[pos] = current_color

        # Apply new colors back
        for pos, color in new_colors.items():
            voxel_data[pos]['color_sum'] = color * voxel_data[pos]['count']

    return voxel_data


def voxelize(
    point_cloud: PointCloud,
    resolution: float = 0.1,
    density_threshold: int = 1,
    color_levels: int = 0,  # 0 = no quantization, 8/16/32 = quantize
    minecraft_mode: bool = False,  # Enable Minecraft-style color continuity
    smoothing_passes: int = 2  # Number of smoothing passes for minecraft mode
) -> VoxelGrid:
    """
    Convert point cloud to voxel grid.

    Args:
        point_cloud: Input point cloud
        resolution: Voxel size in world units
        density_threshold: Minimum points per voxel
        color_levels: Color quantization (0=off, 8/16/32 for quantization)
        minecraft_mode: Apply Minecraft-style color continuity (smooth neighboring colors)
        smoothing_passes: Number of spatial smoothing passes for minecraft mode

    Returns:
        VoxelGrid with colors
    """
    positions = point_cloud.positions
    colors = point_cloud.colors

    # Handle 3DGS color extraction
    if colors is None and point_cloud.sh_coeffs is not None:
        colors = estimate_colors_from_sh(point_cloud.sh_coeffs)

    if colors is None:
        # Height-based grayscale fallback
        height_normalized = (positions[:, 2] - positions[:, 2].min()) / \
                           (positions[:, 2].max() - positions[:, 2].min() + 1e-8)
        colors = (height_normalized[:, np.newaxis] * 255).astype(np.uint8)
        colors = np.repeat(colors, 3, axis=1)

    # Calculate bounds
    min_bounds = positions.min(axis=0)
    max_bounds = positions.max(axis=0)
    grid_size = np.ceil((max_bounds - min_bounds) / resolution).astype(int) + 1

    # Convert to grid coordinates
    grid_coords = ((positions - min_bounds) / resolution).astype(int)

    # Accumulate per voxel
    voxel_data: Dict[Tuple[int, int, int], dict] = {}

    for i in range(len(grid_coords)):
        key = tuple(grid_coords[i])
        if key not in voxel_data:
            voxel_data[key] = {
                'color_sum': np.zeros(3, dtype=np.float64),
                'count': 0
            }
        voxel_data[key]['color_sum'] += colors[i].astype(np.float64)
        voxel_data[key]['count'] += 1

    # Apply Minecraft-style color continuity if enabled
    if minecraft_mode:
        voxel_data = apply_minecraft_color_continuity(
            voxel_data,
            passes=smoothing_passes,
            neighbor_weight=0.3
        )

    # Create voxel grid
    voxel_grid = VoxelGrid(
        resolution=resolution,
        origin=min_bounds,
        grid_size=tuple(grid_size)
    )

    # Process each voxel
    for pos, data in voxel_data.items():
        if data['count'] < density_threshold:
            continue

        avg_color = (data['color_sum'] / data['count']).astype(np.uint8)

        # Quantize if requested
        if color_levels > 0:
            final_color = quantize_color(avg_color, color_levels)
        else:
            final_color = tuple(avg_color)

        voxel_grid.add_voxel(pos, final_color)

    return voxel_grid


if __name__ == "__main__":
    from ply_loader import load_ply
    import sys

    if len(sys.argv) > 1:
        pc = load_ply(sys.argv[1])
        print(f"Loaded {len(pc.positions)} points")

        grid = voxelize(pc, resolution=0.1)
        print(f"Generated {len(grid.voxels)} voxels")
