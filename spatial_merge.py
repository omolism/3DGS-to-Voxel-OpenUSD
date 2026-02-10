"""
Spatial Merge with Texture Atlas
================================
Merge adjacent voxels ignoring color, preserve visual detail via texture atlas.

Key features:
1. Spatial-first merging - combine adjacent voxels regardless of color
2. Texture atlas packing - pack all visible faces into one 0-1 UV texture
3. Hidden face culling - remove faces between adjacent blocks
4. Full color preservation - each pixel in atlas = original voxel color
"""

import numpy as np
from typing import Dict, List, Tuple, Set, Optional
from dataclasses import dataclass, field
from collections import defaultdict


@dataclass
class SpatialBox:
    """A spatially merged box (may contain multiple colors)"""
    min_pos: Tuple[int, int, int]  # Grid position (min corner)
    max_pos: Tuple[int, int, int]  # Grid position (max corner)
    # Colors for each voxel position within this box
    voxel_colors: Dict[Tuple[int, int, int], Tuple[int, int, int]] = field(default_factory=dict)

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
class PackedFace:
    """A face packed into the texture atlas"""
    box_idx: int
    face_dir: str  # '+x', '-x', '+y', '-y', '+z', '-z'
    # Position in atlas (pixel coordinates)
    atlas_x: int
    atlas_y: int
    # Size in atlas (pixels = voxels on this face)
    atlas_w: int
    atlas_h: int
    # World vertices (4 corners)
    vertices: np.ndarray  # (4, 3)
    # Colors grid for this face
    colors: np.ndarray  # (h, w, 3)


@dataclass
class SpatialMeshResult:
    """Result of spatial merging with texture atlas"""
    boxes: List[SpatialBox]
    faces: List[PackedFace]
    atlas_size: int
    atlas_image: np.ndarray  # (size, size, 4) RGBA
    original_voxel_count: int
    merged_box_count: int
    visible_face_count: int
    resolution: float
    origin: np.ndarray

    @property
    def reduction_ratio(self) -> float:
        if self.original_voxel_count == 0:
            return 0
        return 1 - (self.merged_box_count / self.original_voxel_count)


def spatial_merge(
    voxels: Dict[Tuple[int, int, int], Tuple[int, int, int]],
    resolution: float = 0.1,
    origin: np.ndarray = None,
    atlas_size: int = 1024,
    pixels_per_voxel: int = 4
) -> SpatialMeshResult:
    """
    Merge voxels spatially (ignoring color) and create texture atlas.

    Args:
        voxels: Dict mapping (x,y,z) grid position to (r,g,b) color
        resolution: Voxel size in world units
        origin: World origin offset
        atlas_size: Output texture size (e.g., 1024x1024)
        pixels_per_voxel: Pixels per voxel in atlas (higher = more detail)

    Returns:
        SpatialMeshResult with merged boxes, packed faces, and atlas texture
    """
    if origin is None:
        origin = np.zeros(3)

    if not voxels:
        empty_atlas = np.zeros((atlas_size, atlas_size, 4), dtype=np.uint8)
        return SpatialMeshResult([], [], atlas_size, empty_atlas, 0, 0, 0, resolution, origin)

    original_count = len(voxels)

    # Step 1: Spatial greedy merge (ignore colors)
    boxes = greedy_spatial_merge(voxels)

    # Step 2: Collect visible faces with hidden face culling
    all_voxel_set = set(voxels.keys())
    faces_data = collect_visible_faces(boxes, voxels, all_voxel_set, resolution, origin)

    # Step 3: Pack faces into atlas
    packed_faces, atlas_image = pack_faces_to_atlas(
        faces_data, atlas_size, pixels_per_voxel
    )

    return SpatialMeshResult(
        boxes=boxes,
        faces=packed_faces,
        atlas_size=atlas_size,
        atlas_image=atlas_image,
        original_voxel_count=original_count,
        merged_box_count=len(boxes),
        visible_face_count=len(packed_faces),
        resolution=resolution,
        origin=origin
    )


def greedy_spatial_merge(
    voxels: Dict[Tuple[int, int, int], Tuple[int, int, int]]
) -> List[SpatialBox]:
    """
    Greedy merge voxels spatially, ignoring colors.
    Returns list of merged boxes.
    """
    remaining = set(voxels.keys())
    boxes = []

    while remaining:
        # Start from minimum position for deterministic order
        start = min(remaining)

        # Grow box as large as possible
        min_pos, max_pos = grow_spatial_box(start, remaining)

        # Collect colors for voxels in this box
        box_colors = {}
        for x in range(min_pos[0], max_pos[0] + 1):
            for y in range(min_pos[1], max_pos[1] + 1):
                for z in range(min_pos[2], max_pos[2] + 1):
                    pos = (x, y, z)
                    if pos in voxels:
                        box_colors[pos] = voxels[pos]
                        remaining.discard(pos)

        boxes.append(SpatialBox(
            min_pos=min_pos,
            max_pos=max_pos,
            voxel_colors=box_colors
        ))

    return boxes


def grow_spatial_box(
    start: Tuple[int, int, int],
    available: Set[Tuple[int, int, int]]
) -> Tuple[Tuple[int, int, int], Tuple[int, int, int]]:
    """Grow a box from start position as large as possible."""
    min_x, min_y, min_z = start
    max_x, max_y, max_z = start

    # Grow in +X
    while True:
        next_x = max_x + 1
        can_grow = all(
            (next_x, y, z) in available
            for y in range(min_y, max_y + 1)
            for z in range(min_z, max_z + 1)
        )
        if can_grow:
            max_x = next_x
        else:
            break

    # Grow in +Y
    while True:
        next_y = max_y + 1
        can_grow = all(
            (x, next_y, z) in available
            for x in range(min_x, max_x + 1)
            for z in range(min_z, max_z + 1)
        )
        if can_grow:
            max_y = next_y
        else:
            break

    # Grow in +Z
    while True:
        next_z = max_z + 1
        can_grow = all(
            (x, y, next_z) in available
            for x in range(min_x, max_x + 1)
            for y in range(min_y, max_y + 1)
        )
        if can_grow:
            max_z = next_z
        else:
            break

    return ((min_x, min_y, min_z), (max_x, max_y, max_z))


def collect_visible_faces(
    boxes: List[SpatialBox],
    voxels: Dict[Tuple[int, int, int], Tuple[int, int, int]],
    all_voxels: Set[Tuple[int, int, int]],
    resolution: float,
    origin: np.ndarray
) -> List[dict]:
    """
    Collect visible faces from all boxes, culling hidden faces.
    Returns list of face data dicts.
    """
    faces = []

    # Face directions and their normals/offsets
    face_info = {
        '+x': {'normal': (1, 0, 0), 'offset': (1, 0, 0)},
        '-x': {'normal': (-1, 0, 0), 'offset': (0, 0, 0)},
        '+y': {'normal': (0, 1, 0), 'offset': (0, 1, 0)},
        '-y': {'normal': (0, -1, 0), 'offset': (0, 0, 0)},
        '+z': {'normal': (0, 0, 1), 'offset': (0, 0, 1)},
        '-z': {'normal': (0, 0, -1), 'offset': (0, 0, 0)},
    }

    for box_idx, box in enumerate(boxes):
        sx, sy, sz = box.size
        min_p = box.min_pos
        max_p = box.max_pos

        for face_dir, info in face_info.items():
            # Check each voxel on this face of the box
            visible_positions = []

            if face_dir == '+x':
                # Right face: x = max_x, vary y and z
                for y in range(min_p[1], max_p[1] + 1):
                    for z in range(min_p[2], max_p[2] + 1):
                        pos = (max_p[0], y, z)
                        neighbor = (max_p[0] + 1, y, z)
                        if neighbor not in all_voxels:
                            visible_positions.append(pos)
                face_size = (sy, sz)

            elif face_dir == '-x':
                # Left face
                for y in range(min_p[1], max_p[1] + 1):
                    for z in range(min_p[2], max_p[2] + 1):
                        pos = (min_p[0], y, z)
                        neighbor = (min_p[0] - 1, y, z)
                        if neighbor not in all_voxels:
                            visible_positions.append(pos)
                face_size = (sy, sz)

            elif face_dir == '+y':
                # Top face
                for x in range(min_p[0], max_p[0] + 1):
                    for z in range(min_p[2], max_p[2] + 1):
                        pos = (x, max_p[1], z)
                        neighbor = (x, max_p[1] + 1, z)
                        if neighbor not in all_voxels:
                            visible_positions.append(pos)
                face_size = (sx, sz)

            elif face_dir == '-y':
                # Bottom face
                for x in range(min_p[0], max_p[0] + 1):
                    for z in range(min_p[2], max_p[2] + 1):
                        pos = (x, min_p[1], z)
                        neighbor = (x, min_p[1] - 1, z)
                        if neighbor not in all_voxels:
                            visible_positions.append(pos)
                face_size = (sx, sz)

            elif face_dir == '+z':
                # Front face
                for x in range(min_p[0], max_p[0] + 1):
                    for y in range(min_p[1], max_p[1] + 1):
                        pos = (x, y, max_p[2])
                        neighbor = (x, y, max_p[2] + 1)
                        if neighbor not in all_voxels:
                            visible_positions.append(pos)
                face_size = (sx, sy)

            else:  # '-z'
                # Back face
                for x in range(min_p[0], max_p[0] + 1):
                    for y in range(min_p[1], max_p[1] + 1):
                        pos = (x, y, min_p[2])
                        neighbor = (x, y, min_p[2] - 1)
                        if neighbor not in all_voxels:
                            visible_positions.append(pos)
                face_size = (sx, sy)

            # If any part of this face is visible, create face data
            if visible_positions:
                # Get colors for visible voxels
                colors_grid = get_face_colors(box, face_dir, voxels)

                # Calculate world vertices
                vertices = get_face_vertices(box, face_dir, resolution, origin)

                faces.append({
                    'box_idx': box_idx,
                    'face_dir': face_dir,
                    'size': face_size,
                    'colors': colors_grid,
                    'vertices': vertices,
                    'visible_count': len(visible_positions)
                })

    return faces


def get_face_colors(
    box: SpatialBox,
    face_dir: str,
    voxels: Dict[Tuple[int, int, int], Tuple[int, int, int]]
) -> np.ndarray:
    """Get color grid for a face of the box."""
    min_p = box.min_pos
    max_p = box.max_pos
    sx, sy, sz = box.size

    if face_dir in ['+x', '-x']:
        # YZ plane
        colors = np.zeros((sy, sz, 3), dtype=np.uint8)
        x = max_p[0] if face_dir == '+x' else min_p[0]
        for iy, y in enumerate(range(min_p[1], max_p[1] + 1)):
            for iz, z in enumerate(range(min_p[2], max_p[2] + 1)):
                pos = (x, y, z)
                if pos in voxels:
                    colors[iy, iz] = voxels[pos]

    elif face_dir in ['+y', '-y']:
        # XZ plane
        colors = np.zeros((sx, sz, 3), dtype=np.uint8)
        y = max_p[1] if face_dir == '+y' else min_p[1]
        for ix, x in enumerate(range(min_p[0], max_p[0] + 1)):
            for iz, z in enumerate(range(min_p[2], max_p[2] + 1)):
                pos = (x, y, z)
                if pos in voxels:
                    colors[ix, iz] = voxels[pos]

    else:  # +z, -z
        # XY plane
        colors = np.zeros((sx, sy, 3), dtype=np.uint8)
        z = max_p[2] if face_dir == '+z' else min_p[2]
        for ix, x in enumerate(range(min_p[0], max_p[0] + 1)):
            for iy, y in enumerate(range(min_p[1], max_p[1] + 1)):
                pos = (x, y, z)
                if pos in voxels:
                    colors[ix, iy] = voxels[pos]

    return colors


def get_face_vertices(
    box: SpatialBox,
    face_dir: str,
    resolution: float,
    origin: np.ndarray
) -> np.ndarray:
    """Get 4 world-space vertices for a face."""
    min_p = np.array(box.min_pos)
    max_p = np.array(box.max_pos) + 1  # +1 to get outer edge

    # Convert to world coordinates
    min_w = origin + min_p * resolution
    max_w = origin + max_p * resolution

    # Face vertices (counter-clockwise from outside)
    if face_dir == '+x':
        verts = np.array([
            [max_w[0], min_w[1], min_w[2]],
            [max_w[0], max_w[1], min_w[2]],
            [max_w[0], max_w[1], max_w[2]],
            [max_w[0], min_w[1], max_w[2]],
        ])
    elif face_dir == '-x':
        verts = np.array([
            [min_w[0], min_w[1], max_w[2]],
            [min_w[0], max_w[1], max_w[2]],
            [min_w[0], max_w[1], min_w[2]],
            [min_w[0], min_w[1], min_w[2]],
        ])
    elif face_dir == '+y':
        verts = np.array([
            [min_w[0], max_w[1], min_w[2]],
            [max_w[0], max_w[1], min_w[2]],
            [max_w[0], max_w[1], max_w[2]],
            [min_w[0], max_w[1], max_w[2]],
        ])
    elif face_dir == '-y':
        verts = np.array([
            [min_w[0], min_w[1], max_w[2]],
            [max_w[0], min_w[1], max_w[2]],
            [max_w[0], min_w[1], min_w[2]],
            [min_w[0], min_w[1], min_w[2]],
        ])
    elif face_dir == '+z':
        verts = np.array([
            [min_w[0], min_w[1], max_w[2]],
            [min_w[0], max_w[1], max_w[2]],
            [max_w[0], max_w[1], max_w[2]],
            [max_w[0], min_w[1], max_w[2]],
        ])
    else:  # '-z'
        verts = np.array([
            [max_w[0], min_w[1], min_w[2]],
            [max_w[0], max_w[1], min_w[2]],
            [min_w[0], max_w[1], min_w[2]],
            [min_w[0], min_w[1], min_w[2]],
        ])

    return verts


def pack_faces_to_atlas(
    faces_data: List[dict],
    atlas_size: int,
    pixels_per_voxel: int
) -> Tuple[List[PackedFace], np.ndarray]:
    """
    Pack all faces into a texture atlas using simple shelf packing.
    Returns packed faces and atlas image.
    """
    # Sort faces by height (descending) for better packing
    faces_with_size = []
    for i, face in enumerate(faces_data):
        h, w = face['colors'].shape[:2]
        pixel_w = w * pixels_per_voxel
        pixel_h = h * pixels_per_voxel
        faces_with_size.append((i, pixel_w, pixel_h, face))

    # Sort by height descending
    faces_with_size.sort(key=lambda x: -x[2])

    # Simple shelf packing
    atlas = np.zeros((atlas_size, atlas_size, 4), dtype=np.uint8)
    atlas[:, :, 3] = 255  # Full opacity

    packed_faces = []
    shelf_y = 0
    shelf_height = 0
    current_x = 0
    padding = 1  # 1 pixel padding between faces

    for idx, pixel_w, pixel_h, face in faces_with_size:
        # Check if fits on current shelf
        if current_x + pixel_w + padding > atlas_size:
            # Start new shelf
            shelf_y += shelf_height + padding
            shelf_height = 0
            current_x = 0

        # Check if fits vertically
        if shelf_y + pixel_h > atlas_size:
            print(f"Warning: Atlas overflow, face {idx} skipped")
            continue

        # Place face
        atlas_x = current_x
        atlas_y = shelf_y

        # Fill atlas with colors (upscale)
        colors = face['colors']
        for iy in range(colors.shape[0]):
            for ix in range(colors.shape[1]):
                px = atlas_x + ix * pixels_per_voxel
                py = atlas_y + iy * pixels_per_voxel
                color = colors[iy, ix]
                atlas[py:py+pixels_per_voxel, px:px+pixels_per_voxel, :3] = color

        packed_faces.append(PackedFace(
            box_idx=face['box_idx'],
            face_dir=face['face_dir'],
            atlas_x=atlas_x,
            atlas_y=atlas_y,
            atlas_w=pixel_w,
            atlas_h=pixel_h,
            vertices=face['vertices'],
            colors=colors
        ))

        current_x += pixel_w + padding
        shelf_height = max(shelf_height, pixel_h)

    return packed_faces, atlas


def print_spatial_mesh_stats(result: SpatialMeshResult):
    """Print spatial mesh statistics."""
    print(f"\n{'='*50}")
    print("SPATIAL MESH + ATLAS STATISTICS")
    print(f"{'='*50}")
    print(f"Original voxels:  {result.original_voxel_count:,}")
    print(f"Merged boxes:     {result.merged_box_count:,}")
    print(f"Reduction:        {result.reduction_ratio*100:.1f}%")
    print(f"Visible faces:    {result.visible_face_count:,}")
    print(f"Atlas size:       {result.atlas_size}x{result.atlas_size}")

    if result.boxes:
        volumes = [b.volume for b in result.boxes]
        print(f"\nBox sizes:")
        print(f"  Min volume: {min(volumes)}")
        print(f"  Max volume: {max(volumes)}")
        print(f"  Avg volume: {np.mean(volumes):.1f}")


if __name__ == "__main__":
    print("Testing Spatial Merge...")

    # Create test voxels with varied colors
    test_voxels = {}
    for x in range(10):
        for y in range(10):
            for z in range(10):
                # Gradient color
                r = int(x * 25)
                g = int(y * 25)
                b = int(z * 25)
                test_voxels[(x, y, z)] = (r, g, b)

    result = spatial_merge(test_voxels, resolution=0.1, atlas_size=256, pixels_per_voxel=2)
    print_spatial_mesh_stats(result)

    # Save test atlas
    from PIL import Image
    img = Image.fromarray(result.atlas_image)
    img.save("test_atlas.png")
    print(f"\nSaved test_atlas.png")
