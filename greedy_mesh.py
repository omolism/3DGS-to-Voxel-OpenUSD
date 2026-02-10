"""
Greedy Meshing Algorithm
========================
Combines adjacent voxels into larger blocks using multiple strategies:
1. Same-color merging (original)
2. Spatial continuity - merge neighbors with color tolerance
3. Region growing - expand from seed points

Dramatically reduces polygon count for better render performance
"""

import numpy as np
from typing import Dict, List, Tuple, Optional, Set
from dataclasses import dataclass, field
from collections import deque


@dataclass
class MergedBox:
    """A merged voxel block"""
    min_pos: Tuple[int, int, int]  # Grid position (min corner)
    max_pos: Tuple[int, int, int]  # Grid position (max corner)
    color: Tuple[int, int, int]    # RGB color

    @property
    def size(self) -> Tuple[int, int, int]:
        return (
            self.max_pos[0] - self.min_pos[0] + 1,
            self.max_pos[1] - self.min_pos[1] + 1,
            self.max_pos[2] - self.min_pos[2] + 1
        )

    @property
    def volume(self) -> int:
        s = self.size
        return s[0] * s[1] * s[2]


@dataclass
class GreedyMeshResult:
    """Result of greedy meshing"""
    boxes: List[MergedBox]
    original_voxel_count: int
    merged_box_count: int
    resolution: float
    origin: np.ndarray

    # Color atlas data
    unique_colors: List[Tuple[int, int, int]] = field(default_factory=list)
    color_to_uv: Dict[Tuple[int, int, int], Tuple[float, float]] = field(default_factory=dict)

    @property
    def reduction_ratio(self) -> float:
        if self.original_voxel_count == 0:
            return 0
        return 1 - (self.merged_box_count / self.original_voxel_count)


def color_distance(c1: Tuple[int, int, int], c2: Tuple[int, int, int]) -> float:
    """Calculate Euclidean distance between two RGB colors."""
    return np.sqrt(sum((a - b) ** 2 for a, b in zip(c1, c2)))


def region_grow_merge(
    voxels: Dict[Tuple[int, int, int], Tuple[int, int, int]],
    color_tolerance: float = 30.0
) -> Dict[Tuple[int, int, int], Tuple[int, int, int]]:
    """
    Region growing: merge spatially connected voxels with similar colors.

    Each connected region gets the average color of all its voxels.
    This creates larger uniform color regions for better greedy meshing.

    Args:
        voxels: Original voxel dict
        color_tolerance: Max color distance to merge (0-255 scale, ~30 is good)

    Returns:
        New voxel dict with merged colors
    """
    if not voxels:
        return {}

    # 6-connected neighbors
    neighbors_6 = [(1,0,0), (-1,0,0), (0,1,0), (0,-1,0), (0,0,1), (0,0,-1)]

    remaining = set(voxels.keys())
    new_voxels = {}

    while remaining:
        # Start new region from arbitrary voxel
        seed = next(iter(remaining))
        seed_color = voxels[seed]

        # BFS to find all connected voxels with similar color
        region = []
        queue = deque([seed])
        visited = {seed}

        while queue:
            pos = queue.popleft()
            pos_color = voxels[pos]

            # Check if color is similar enough to seed
            if color_distance(pos_color, seed_color) <= color_tolerance:
                region.append(pos)

                # Add unvisited neighbors
                for dx, dy, dz in neighbors_6:
                    neighbor = (pos[0] + dx, pos[1] + dy, pos[2] + dz)
                    if neighbor in remaining and neighbor not in visited:
                        visited.add(neighbor)
                        queue.append(neighbor)

        # Calculate average color for region
        if region:
            colors = [voxels[p] for p in region]
            avg_color = tuple(int(np.mean([c[i] for c in colors])) for i in range(3))

            # Assign average color to all voxels in region
            for pos in region:
                new_voxels[pos] = avg_color
                remaining.discard(pos)

    return new_voxels


def greedy_mesh(
    voxels: Dict[Tuple[int, int, int], Tuple[int, int, int]],
    resolution: float = 0.1,
    origin: np.ndarray = None,
    color_tolerance: float = 0.0,
    merge_mode: str = "exact"
) -> GreedyMeshResult:
    """
    Apply greedy meshing to combine adjacent voxels into larger boxes.

    Args:
        voxels: Dict mapping (x,y,z) grid position to (r,g,b) color
        resolution: Voxel size in world units
        origin: World origin offset
        color_tolerance: Color distance threshold for merging (0=exact match only)
        merge_mode:
            - "exact": Only merge same-color voxels (original behavior)
            - "region": Region growing with color tolerance (better for organic shapes)
            - "aggressive": Very aggressive merging for stylized look

    Returns:
        GreedyMeshResult with merged boxes
    """
    if origin is None:
        origin = np.zeros(3)

    if not voxels:
        return GreedyMeshResult([], 0, 0, resolution, origin)

    original_count = len(voxels)

    # Pre-process: merge similar colors in connected regions
    if merge_mode == "region" and color_tolerance > 0:
        voxels = region_grow_merge(voxels, color_tolerance)
    elif merge_mode == "aggressive":
        # Very aggressive: high tolerance
        voxels = region_grow_merge(voxels, color_tolerance if color_tolerance > 0 else 50.0)

    # Group voxels by color for better merging
    color_groups: Dict[Tuple[int, int, int], Set[Tuple[int, int, int]]] = {}
    for pos, color in voxels.items():
        # Normalize color to tuple of ints
        color = tuple(int(c) for c in color)
        if color not in color_groups:
            color_groups[color] = set()
        color_groups[color].add(pos)

    all_boxes = []

    # Process each color group
    for color, positions in color_groups.items():
        positions_set = set(positions)
        boxes = greedy_merge_single_color(positions_set, color)
        all_boxes.extend(boxes)

    # Build color atlas mapping
    unique_colors = list(color_groups.keys())
    color_to_uv = build_color_uv_mapping(unique_colors)

    result = GreedyMeshResult(
        boxes=all_boxes,
        original_voxel_count=original_count,
        merged_box_count=len(all_boxes),
        resolution=resolution,
        origin=origin,
        unique_colors=unique_colors,
        color_to_uv=color_to_uv
    )

    return result


def greedy_merge_single_color(
    positions: Set[Tuple[int, int, int]],
    color: Tuple[int, int, int]
) -> List[MergedBox]:
    """
    Greedy merge voxels of a single color into boxes.
    Uses slice-based 2D greedy algorithm.
    """
    if not positions:
        return []

    boxes = []
    remaining = set(positions)

    while remaining:
        # Pick a starting voxel
        start = min(remaining)  # Deterministic order

        # Grow box greedily
        box = grow_box(start, remaining)
        boxes.append(MergedBox(
            min_pos=box[0],
            max_pos=box[1],
            color=color
        ))

        # Remove merged voxels
        for x in range(box[0][0], box[1][0] + 1):
            for y in range(box[0][1], box[1][1] + 1):
                for z in range(box[0][2], box[1][2] + 1):
                    remaining.discard((x, y, z))

    return boxes


def grow_box(
    start: Tuple[int, int, int],
    available: Set[Tuple[int, int, int]]
) -> Tuple[Tuple[int, int, int], Tuple[int, int, int]]:
    """
    Grow a box from start position as large as possible.
    Returns (min_corner, max_corner).
    """
    min_x, min_y, min_z = start
    max_x, max_y, max_z = start

    # Grow in +X direction
    while True:
        next_x = max_x + 1
        can_grow = True
        for y in range(min_y, max_y + 1):
            for z in range(min_z, max_z + 1):
                if (next_x, y, z) not in available:
                    can_grow = False
                    break
            if not can_grow:
                break
        if can_grow:
            max_x = next_x
        else:
            break

    # Grow in +Y direction
    while True:
        next_y = max_y + 1
        can_grow = True
        for x in range(min_x, max_x + 1):
            for z in range(min_z, max_z + 1):
                if (x, next_y, z) not in available:
                    can_grow = False
                    break
            if not can_grow:
                break
        if can_grow:
            max_y = next_y
        else:
            break

    # Grow in +Z direction
    while True:
        next_z = max_z + 1
        can_grow = True
        for x in range(min_x, max_x + 1):
            for y in range(min_y, max_y + 1):
                if (x, y, next_z) not in available:
                    can_grow = False
                    break
            if not can_grow:
                break
        if can_grow:
            max_z = next_z
        else:
            break

    return ((min_x, min_y, min_z), (max_x, max_y, max_z))


def build_color_uv_mapping(
    colors: List[Tuple[int, int, int]]
) -> Dict[Tuple[int, int, int], Tuple[float, float]]:
    """
    Build UV mapping for color atlas.
    Each color gets a unique UV coordinate in the atlas.
    """
    n = len(colors)
    if n == 0:
        return {}

    # Calculate atlas grid size
    grid_size = int(np.ceil(np.sqrt(n)))

    color_to_uv = {}
    for i, color in enumerate(colors):
        row = i // grid_size
        col = i % grid_size
        # UV at center of each cell
        u = (col + 0.5) / grid_size
        v = (row + 0.5) / grid_size
        color_to_uv[color] = (u, v)

    return color_to_uv


def generate_color_atlas(
    colors: List[Tuple[int, int, int]],
    cell_size: int = 32
) -> np.ndarray:
    """
    Generate color atlas texture.

    Args:
        colors: List of RGB colors
        cell_size: Pixel size of each color cell

    Returns:
        RGBA numpy array (can be saved as PNG)
    """
    n = len(colors)
    if n == 0:
        return np.zeros((cell_size, cell_size, 4), dtype=np.uint8)

    grid_size = int(np.ceil(np.sqrt(n)))
    atlas_size = grid_size * cell_size

    atlas = np.zeros((atlas_size, atlas_size, 4), dtype=np.uint8)
    atlas[:, :, 3] = 255  # Full opacity

    for i, color in enumerate(colors):
        row = i // grid_size
        col = i % grid_size

        y_start = row * cell_size
        y_end = y_start + cell_size
        x_start = col * cell_size
        x_end = x_start + cell_size

        atlas[y_start:y_end, x_start:x_end, 0] = color[0]
        atlas[y_start:y_end, x_start:x_end, 1] = color[1]
        atlas[y_start:y_end, x_start:x_end, 2] = color[2]

    return atlas


def save_color_atlas(
    colors: List[Tuple[int, int, int]],
    output_path: str,
    cell_size: int = 32
) -> str:
    """Save color atlas as PNG image."""
    try:
        from PIL import Image
    except ImportError:
        print("PIL not installed. Install with: pip install Pillow")
        return None

    atlas = generate_color_atlas(colors, cell_size)
    img = Image.fromarray(atlas, 'RGBA')
    img.save(output_path)
    print(f"Saved color atlas: {output_path} ({img.width}x{img.height})")
    return output_path


def print_mesh_stats(result: GreedyMeshResult):
    """Print meshing statistics."""
    print(f"\n{'='*50}")
    print("GREEDY MESH STATISTICS")
    print(f"{'='*50}")
    print(f"Original voxels:  {result.original_voxel_count:,}")
    print(f"Merged boxes:     {result.merged_box_count:,}")
    print(f"Reduction:        {result.reduction_ratio*100:.1f}%")
    print(f"Unique colors:    {len(result.unique_colors)}")

    original_faces = result.original_voxel_count * 6
    merged_faces = result.merged_box_count * 6
    print(f"\nFace count:")
    print(f"  Before: {original_faces:,}")
    print(f"  After:  {merged_faces:,}")
    print(f"  Saved:  {original_faces - merged_faces:,} ({(1-merged_faces/original_faces)*100:.1f}%)")

    if result.boxes:
        volumes = [b.volume for b in result.boxes]
        print(f"\nBox sizes:")
        print(f"  Min volume: {min(volumes)}")
        print(f"  Max volume: {max(volumes)}")
        print(f"  Avg volume: {np.mean(volumes):.1f}")


if __name__ == "__main__":
    print("Testing Greedy Mesh...")

    test_voxels = {}
    for x in range(10):
        for y in range(10):
            for z in range(10):
                test_voxels[(x, y, z)] = (255, 0, 0)

    for x in range(5):
        for y in range(5):
            test_voxels[(x + 15, y, 0)] = (0, 255, 0)

    result = greedy_mesh(test_voxels)
    print_mesh_stats(result)
