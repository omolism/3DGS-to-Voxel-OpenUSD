"""
USD Point Instancer Exporter
============================
Uses USD's PointInstancer to efficiently render millions of voxels.

Benefits over merged mesh:
1. Memory efficient - single cube prototype, millions of instances
2. GPU instancing - massive performance gains
3. Per-instance attributes - position, color, scale
4. True USD advantage - native scene description optimization

This approach is ideal when:
- You want to preserve individual voxel identity
- Need per-voxel color variation
- Working with very large datasets (millions of points)
- Want to leverage USD's native instancing for rendering
"""

import numpy as np
from typing import Dict, Tuple, List, Optional
import os
from PIL import Image


def export_usd_instanced(
    voxels: Dict[Tuple[int, int, int], Tuple[int, int, int]],
    output_path: str,
    resolution: float = 0.1,
    origin: np.ndarray = None,
    up_axis: str = "Z",
    meters_per_unit: float = 0.01,
    cube_style: str = "solid",  # "solid", "beveled", "rounded"
    color_mode: str = "displayColor",  # "displayColor" or "prototype"
    color_quantize: int = 64,  # Quantize colors to reduce material count (0=no quantize)
    shape: str = "cube",  # "cube", "sphere", "cross"
) -> Dict[str, str]:
    """
    Export voxels as USD PointInstancer with per-instance colors.

    This is the TRUE USD way - single cube prototype, instanced millions of times.
    Each instance has its own position and color.

    Args:
        voxels: Dict mapping (x,y,z) grid position to (r,g,b) color
        output_path: Output .usd file path
        resolution: Voxel size in world units
        origin: World origin offset
        up_axis: Scene up axis ("Y" or "Z")
        meters_per_unit: Scene scale
        cube_style: Prototype style - "solid", "beveled", "rounded"
        color_mode: "displayColor" (per-instance) or "prototype" (per-color prototype with material)
        color_quantize: Quantize colors to N levels per channel (reduces unique colors)
        shape: Prototype shape - "cube", "sphere", "cross"

    Returns:
        Dict with paths to generated files
    """
    if origin is None:
        origin = np.zeros(3)

    # Always save as .usda first (ASCII), conversion to usdc happens in pipeline
    base, ext = os.path.splitext(output_path)
    if ext.lower() == '.usdc':
        # Save as usda first, pipeline will convert
        output_path = base + '.usda'
    elif ext.lower() not in ('.usd', '.usda'):
        output_path = base + '.usda'

    output_dir = os.path.dirname(output_path) or '.'
    os.makedirs(output_dir, exist_ok=True)

    # Quantize colors if requested
    def quantize_color(r, g, b, levels):
        if levels <= 0:
            return (r, g, b)
        step = 256 // levels
        qr = (r // step) * step + step // 2
        qg = (g // step) * step + step // 2
        qb = (b // step) * step + step // 2
        return (min(qr, 255), min(qg, 255), min(qb, 255))

    # Convert voxels to arrays, optionally quantizing colors
    positions = []
    colors = []

    for (gx, gy, gz), (r, g, b) in voxels.items():
        # World position (center of voxel)
        wx = origin[0] + (gx + 0.5) * resolution
        wy = origin[1] + (gy + 0.5) * resolution
        wz = origin[2] + (gz + 0.5) * resolution
        positions.append((wx, wy, wz))

        if color_quantize > 0:
            qr, qg, qb = quantize_color(r, g, b, color_quantize)
            colors.append((qr/255.0, qg/255.0, qb/255.0))
        else:
            colors.append((r/255.0, g/255.0, b/255.0))

    # Choose export mode
    if color_mode == "prototype":
        # Group by color, create one prototype per color with material
        usd_content = generate_prototype_per_color_usd(
            positions=positions,
            colors=colors,
            scale=resolution,
            up_axis=up_axis,
            meters_per_unit=meters_per_unit,
            shape=shape,
        )
        unique_colors = len(set(colors))
        print(f"Exported USD (Prototype-per-Color): {output_path}")
        print(f"  Instances: {len(positions):,}")
        print(f"  Unique colors (prototypes): {unique_colors}")
        print(f"  Shape: {shape}")
    elif color_mode == "vertexColor":
        # Single prototype with per-instance vertex color (primvars:displayColor)
        usd_content = generate_vertex_color_instancer_usd(
            positions=positions,
            colors=colors,
            scale=resolution,
            up_axis=up_axis,
            meters_per_unit=meters_per_unit,
        )
        print(f"Exported USD (Vertex Color Instancer): {output_path}")
        print(f"  Instances: {len(positions):,}")
        print(f"  Single Cube prototype with per-instance displayColor")
    elif color_mode == "points":
        # GeomPoints - simplest, most compatible
        usd_content = generate_geom_points_usd(
            positions=positions,
            colors=colors,
            scale=resolution,
            up_axis=up_axis,
            meters_per_unit=meters_per_unit,
        )
        print(f"Exported USD (GeomPoints): {output_path}")
        print(f"  Points: {len(positions):,}")
        print(f"  Per-point displayColor")
    else:
        # Single prototype with per-instance displayColor (old method)
        usd_content = generate_instancer_usd(
            positions=positions,
            colors=colors,
            scale=resolution,
            up_axis=up_axis,
            meters_per_unit=meters_per_unit,
            cube_style=cube_style
        )
        print(f"Exported USD (Point Instancer): {output_path}")
        print(f"  Instances: {len(positions):,}")

    print(f"  Resolution: {resolution}")
    print(f"  Style: {cube_style}")

    with open(output_path, 'w') as f:
        f.write(usd_content)

    return {'usd': output_path}


def get_shape_geometry(shape: str) -> str:
    """Generate USD geometry string for different shapes."""

    if shape == "sphere":
        # UV Sphere approximation (icosphere-like)
        return '''            uniform token subdivisionScheme = "catmullClark"
            int subdivisionLevel = 2
            point3f[] points = [
                (0, -1, 0),
                (0.7236, -0.4472, 0.5257), (-0.2764, -0.4472, 0.8506),
                (-0.8944, -0.4472, 0), (-0.2764, -0.4472, -0.8506),
                (0.7236, -0.4472, -0.5257), (0.2764, 0.4472, 0.8506),
                (-0.7236, 0.4472, 0.5257), (-0.7236, 0.4472, -0.5257),
                (0.2764, 0.4472, -0.8506), (0.8944, 0.4472, 0),
                (0, 1, 0)
            ]
            int[] faceVertexCounts = [3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3]
            int[] faceVertexIndices = [
                0, 1, 2, 0, 2, 3, 0, 3, 4, 0, 4, 5, 0, 5, 1,
                11, 6, 7, 11, 7, 8, 11, 8, 9, 11, 9, 10, 11, 10, 6,
                1, 10, 6, 1, 6, 2, 2, 6, 7, 2, 7, 3, 3, 7, 8,
                3, 8, 4, 4, 8, 9, 4, 9, 5, 5, 9, 10, 5, 10, 1
            ]'''

    elif shape == "cross":
        # 3D cross: center cube + 6 arm extensions (no overlapping geometry)
        # Center cube from -t to +t, arms extend from t to 1 (and -t to -1)
        t = 0.35  # thickness (half-width of center cube)
        # Structure: 1 center cube (6 faces) + 6 arm caps (6 faces) + 6*4 arm sides (24 faces) = 36 faces
        # Simplified: just use center cube + 6 rectangular prism caps
        return f'''            uniform token subdivisionScheme = "none"
            point3f[] points = [
                # Center cube - 6 faces, 24 vertices
                # -X face (0-3)
                (-{t}, -{t}, -{t}), (-{t}, -{t}, {t}), (-{t}, {t}, {t}), (-{t}, {t}, -{t}),
                # +X face (4-7)
                ({t}, -{t}, -{t}), ({t}, {t}, -{t}), ({t}, {t}, {t}), ({t}, -{t}, {t}),
                # -Y face (8-11)
                (-{t}, -{t}, -{t}), ({t}, -{t}, -{t}), ({t}, -{t}, {t}), (-{t}, -{t}, {t}),
                # +Y face (12-15)
                (-{t}, {t}, -{t}), (-{t}, {t}, {t}), ({t}, {t}, {t}), ({t}, {t}, -{t}),
                # -Z face (16-19)
                (-{t}, -{t}, -{t}), (-{t}, {t}, -{t}), ({t}, {t}, -{t}), ({t}, -{t}, -{t}),
                # +Z face (20-23)
                (-{t}, -{t}, {t}), ({t}, -{t}, {t}), ({t}, {t}, {t}), (-{t}, {t}, {t}),

                # -X arm (from -1 to -t): 5 faces (no +X face, it's the center)
                # -X cap (24-27)
                (-1, -{t}, -{t}), (-1, {t}, -{t}), (-1, {t}, {t}), (-1, -{t}, {t}),
                # -X arm sides: -Y (28-31)
                (-1, -{t}, -{t}), (-1, -{t}, {t}), (-{t}, -{t}, {t}), (-{t}, -{t}, -{t}),
                # -X arm sides: +Y (32-35)
                (-1, {t}, -{t}), (-{t}, {t}, -{t}), (-{t}, {t}, {t}), (-1, {t}, {t}),
                # -X arm sides: -Z (36-39)
                (-1, -{t}, -{t}), (-{t}, -{t}, -{t}), (-{t}, {t}, -{t}), (-1, {t}, -{t}),
                # -X arm sides: +Z (40-43)
                (-1, -{t}, {t}), (-1, {t}, {t}), (-{t}, {t}, {t}), (-{t}, -{t}, {t}),

                # +X arm (from t to 1): 5 faces
                # +X cap (44-47)
                (1, -{t}, -{t}), (1, -{t}, {t}), (1, {t}, {t}), (1, {t}, -{t}),
                # +X arm sides: -Y (48-51)
                ({t}, -{t}, -{t}), ({t}, -{t}, {t}), (1, -{t}, {t}), (1, -{t}, -{t}),
                # +X arm sides: +Y (52-55)
                ({t}, {t}, -{t}), (1, {t}, -{t}), (1, {t}, {t}), ({t}, {t}, {t}),
                # +X arm sides: -Z (56-59)
                ({t}, -{t}, -{t}), (1, -{t}, -{t}), (1, {t}, -{t}), ({t}, {t}, -{t}),
                # +X arm sides: +Z (60-63)
                ({t}, -{t}, {t}), ({t}, {t}, {t}), (1, {t}, {t}), (1, -{t}, {t}),

                # -Y arm (from -1 to -t): 5 faces
                # -Y cap (64-67)
                (-{t}, -1, -{t}), (-{t}, -1, {t}), ({t}, -1, {t}), ({t}, -1, -{t}),
                # -Y arm sides: -X (68-71)
                (-{t}, -1, -{t}), (-{t}, -{t}, -{t}), (-{t}, -{t}, {t}), (-{t}, -1, {t}),
                # -Y arm sides: +X (72-75)
                ({t}, -1, -{t}), ({t}, -1, {t}), ({t}, -{t}, {t}), ({t}, -{t}, -{t}),
                # -Y arm sides: -Z (76-79)
                (-{t}, -1, -{t}), ({t}, -1, -{t}), ({t}, -{t}, -{t}), (-{t}, -{t}, -{t}),
                # -Y arm sides: +Z (80-83)
                (-{t}, -1, {t}), (-{t}, -{t}, {t}), ({t}, -{t}, {t}), ({t}, -1, {t}),

                # +Y arm (from t to 1): 5 faces
                # +Y cap (84-87)
                (-{t}, 1, -{t}), ({t}, 1, -{t}), ({t}, 1, {t}), (-{t}, 1, {t}),
                # +Y arm sides: -X (88-91)
                (-{t}, {t}, -{t}), (-{t}, 1, -{t}), (-{t}, 1, {t}), (-{t}, {t}, {t}),
                # +Y arm sides: +X (92-95)
                ({t}, {t}, -{t}), ({t}, {t}, {t}), ({t}, 1, {t}), ({t}, 1, -{t}),
                # +Y arm sides: -Z (96-99)
                (-{t}, {t}, -{t}), (-{t}, 1, -{t}), ({t}, 1, -{t}), ({t}, {t}, -{t}),
                # +Y arm sides: +Z (100-103)
                (-{t}, {t}, {t}), ({t}, {t}, {t}), ({t}, 1, {t}), (-{t}, 1, {t}),

                # -Z arm (from -1 to -t): 5 faces
                # -Z cap (104-107)
                (-{t}, -{t}, -1), ({t}, -{t}, -1), ({t}, {t}, -1), (-{t}, {t}, -1),
                # -Z arm sides: -X (108-111)
                (-{t}, -{t}, -1), (-{t}, {t}, -1), (-{t}, {t}, -{t}), (-{t}, -{t}, -{t}),
                # -Z arm sides: +X (112-115)
                ({t}, -{t}, -1), ({t}, -{t}, -{t}), ({t}, {t}, -{t}), ({t}, {t}, -1),
                # -Z arm sides: -Y (116-119)
                (-{t}, -{t}, -1), (-{t}, -{t}, -{t}), ({t}, -{t}, -{t}), ({t}, -{t}, -1),
                # -Z arm sides: +Y (120-123)
                (-{t}, {t}, -1), ({t}, {t}, -1), ({t}, {t}, -{t}), (-{t}, {t}, -{t}),

                # +Z arm (from t to 1): 5 faces
                # +Z cap (124-127)
                (-{t}, -{t}, 1), (-{t}, {t}, 1), ({t}, {t}, 1), ({t}, -{t}, 1),
                # +Z arm sides: -X (128-131)
                (-{t}, -{t}, {t}), (-{t}, -{t}, 1), (-{t}, {t}, 1), (-{t}, {t}, {t}),
                # +Z arm sides: +X (132-135)
                ({t}, -{t}, {t}), ({t}, {t}, {t}), ({t}, {t}, 1), ({t}, -{t}, 1),
                # +Z arm sides: -Y (136-139)
                (-{t}, -{t}, {t}), ({t}, -{t}, {t}), ({t}, -{t}, 1), (-{t}, -{t}, 1),
                # +Z arm sides: +Y (140-143)
                (-{t}, {t}, {t}), (-{t}, {t}, 1), ({t}, {t}, 1), ({t}, {t}, {t})
            ]
            int[] faceVertexCounts = [4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4]
            int[] faceVertexIndices = [
                0,1,2,3, 4,5,6,7, 8,9,10,11, 12,13,14,15, 16,17,18,19, 20,21,22,23,
                24,25,26,27, 28,29,30,31, 32,33,34,35, 36,37,38,39, 40,41,42,43,
                44,45,46,47, 48,49,50,51, 52,53,54,55, 56,57,58,59, 60,61,62,63,
                64,65,66,67, 68,69,70,71, 72,73,74,75, 76,77,78,79, 80,81,82,83,
                84,85,86,87, 88,89,90,91, 92,93,94,95, 96,97,98,99, 100,101,102,103,
                104,105,106,107, 108,109,110,111, 112,113,114,115, 116,117,118,119, 120,121,122,123,
                124,125,126,127, 128,129,130,131, 132,133,134,135, 136,137,138,139, 140,141,142,143
            ]
            normal3f[] normals = [
                # Center cube normals
                (-1,0,0),(-1,0,0),(-1,0,0),(-1,0,0),
                (1,0,0),(1,0,0),(1,0,0),(1,0,0),
                (0,-1,0),(0,-1,0),(0,-1,0),(0,-1,0),
                (0,1,0),(0,1,0),(0,1,0),(0,1,0),
                (0,0,-1),(0,0,-1),(0,0,-1),(0,0,-1),
                (0,0,1),(0,0,1),(0,0,1),(0,0,1),
                # -X arm normals
                (-1,0,0),(-1,0,0),(-1,0,0),(-1,0,0),
                (0,-1,0),(0,-1,0),(0,-1,0),(0,-1,0),
                (0,1,0),(0,1,0),(0,1,0),(0,1,0),
                (0,0,-1),(0,0,-1),(0,0,-1),(0,0,-1),
                (0,0,1),(0,0,1),(0,0,1),(0,0,1),
                # +X arm normals
                (1,0,0),(1,0,0),(1,0,0),(1,0,0),
                (0,-1,0),(0,-1,0),(0,-1,0),(0,-1,0),
                (0,1,0),(0,1,0),(0,1,0),(0,1,0),
                (0,0,-1),(0,0,-1),(0,0,-1),(0,0,-1),
                (0,0,1),(0,0,1),(0,0,1),(0,0,1),
                # -Y arm normals
                (0,-1,0),(0,-1,0),(0,-1,0),(0,-1,0),
                (-1,0,0),(-1,0,0),(-1,0,0),(-1,0,0),
                (1,0,0),(1,0,0),(1,0,0),(1,0,0),
                (0,0,-1),(0,0,-1),(0,0,-1),(0,0,-1),
                (0,0,1),(0,0,1),(0,0,1),(0,0,1),
                # +Y arm normals
                (0,1,0),(0,1,0),(0,1,0),(0,1,0),
                (-1,0,0),(-1,0,0),(-1,0,0),(-1,0,0),
                (1,0,0),(1,0,0),(1,0,0),(1,0,0),
                (0,0,-1),(0,0,-1),(0,0,-1),(0,0,-1),
                (0,0,1),(0,0,1),(0,0,1),(0,0,1),
                # -Z arm normals
                (0,0,-1),(0,0,-1),(0,0,-1),(0,0,-1),
                (-1,0,0),(-1,0,0),(-1,0,0),(-1,0,0),
                (1,0,0),(1,0,0),(1,0,0),(1,0,0),
                (0,-1,0),(0,-1,0),(0,-1,0),(0,-1,0),
                (0,1,0),(0,1,0),(0,1,0),(0,1,0),
                # +Z arm normals
                (0,0,1),(0,0,1),(0,0,1),(0,0,1),
                (-1,0,0),(-1,0,0),(-1,0,0),(-1,0,0),
                (1,0,0),(1,0,0),(1,0,0),(1,0,0),
                (0,-1,0),(0,-1,0),(0,-1,0),(0,-1,0),
                (0,1,0),(0,1,0),(0,1,0),(0,1,0)
            ] (
                interpolation = "faceVarying"
            )'''

    else:  # cube (default)
        # Each face has 4 unique vertices with correct CCW winding (looking from outside)
        # Face order: -Z, +Z, -Y, +Y, -X, +X
        return '''            uniform token subdivisionScheme = "none"
            point3f[] points = [
                (-1, -1, -1), (-1, 1, -1), (1, 1, -1), (1, -1, -1),
                (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1),
                (-1, -1, -1), (1, -1, -1), (1, -1, 1), (-1, -1, 1),
                (-1, 1, -1), (-1, 1, 1), (1, 1, 1), (1, 1, -1),
                (-1, -1, -1), (-1, -1, 1), (-1, 1, 1), (-1, 1, -1),
                (1, -1, -1), (1, 1, -1), (1, 1, 1), (1, -1, 1)
            ]
            int[] faceVertexCounts = [4, 4, 4, 4, 4, 4]
            int[] faceVertexIndices = [
                0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11,
                12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23
            ]
            normal3f[] normals = [
                (0, 0, -1), (0, 0, -1), (0, 0, -1), (0, 0, -1),
                (0, 0, 1), (0, 0, 1), (0, 0, 1), (0, 0, 1),
                (0, -1, 0), (0, -1, 0), (0, -1, 0), (0, -1, 0),
                (0, 1, 0), (0, 1, 0), (0, 1, 0), (0, 1, 0),
                (-1, 0, 0), (-1, 0, 0), (-1, 0, 0), (-1, 0, 0),
                (1, 0, 0), (1, 0, 0), (1, 0, 0), (1, 0, 0)
            ] (
                interpolation = "faceVarying"
            )'''


def generate_prototype_per_color_usd(
    positions: List[Tuple[float, float, float]],
    colors: List[Tuple[float, float, float]],
    scale: float,
    up_axis: str,
    meters_per_unit: float,
    shape: str = "cube",  # "cube", "sphere", "cross"
) -> str:
    """
    Generate USD with one prototype per unique color.
    Each prototype has its own material - works in Unreal Engine.
    """
    # Group instances by color
    color_to_instances: Dict[Tuple[float, float, float], List[int]] = {}
    for i, color in enumerate(colors):
        # Round to avoid floating point issues
        color_key = (round(color[0], 4), round(color[1], 4), round(color[2], 4))
        if color_key not in color_to_instances:
            color_to_instances[color_key] = []
        color_to_instances[color_key].append(i)

    # Calculate extent
    pos_array = np.array(positions)
    min_pt = pos_array.min(axis=0) - scale/2
    max_pt = pos_array.max(axis=0) + scale/2
    extent_str = f"[({min_pt[0]:.4f}, {min_pt[1]:.4f}, {min_pt[2]:.4f}), ({max_pt[0]:.4f}, {max_pt[1]:.4f}, {max_pt[2]:.4f})]"

    half_scale = scale / 2.0

    # Generate materials
    materials_content = ""
    for i, color in enumerate(color_to_instances.keys()):
        r, g, b = color
        materials_content += f'''
        def Material "Mat_{i}"
        {{
            token outputs:surface.connect = </VoxelScene/Materials/Mat_{i}/Shader.outputs:surface>
            def Shader "Shader"
            {{
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor = ({r:.4f}, {g:.4f}, {b:.4f})
                float inputs:roughness = 0.5
                float inputs:metallic = 0.0
                token outputs:surface
            }}
        }}
'''

    # Generate prototypes based on shape
    prototypes_content = ""
    prototype_refs = []

    # Get shape geometry
    shape_geo = get_shape_geometry(shape)

    for i, color in enumerate(color_to_instances.keys()):
        prototype_refs.append(f"</VoxelScene/Prototypes/Shape_{i}>")
        prototypes_content += f'''
        def Mesh "Shape_{i}" (
            prepend apiSchemas = ["MaterialBindingAPI"]
        )
        {{
            rel material:binding = </VoxelScene/Materials/Mat_{i}>
{shape_geo}
        }}
'''

    # Hide prototypes scope - prototypes should only be visible through instancing
    prototypes_visibility = 'token visibility = "invisible"'

    # Build protoIndices - map each instance to its color's prototype index
    color_to_proto_idx = {color: i for i, color in enumerate(color_to_instances.keys())}
    proto_indices = []
    for color in colors:
        color_key = (round(color[0], 4), round(color[1], 4), round(color[2], 4))
        proto_indices.append(color_to_proto_idx[color_key])

    # Format arrays
    positions_str = format_vec3_array(positions)
    proto_indices_str = ", ".join(map(str, proto_indices))
    orientations_str = ", ".join(["(1, 0, 0, 0)"] * len(positions))
    scales_str = ", ".join([f"({half_scale:.6f}, {half_scale:.6f}, {half_scale:.6f})"] * len(positions))
    prototype_refs_str = ",\n            ".join(prototype_refs)

    return f'''#usda 1.0
(
    defaultPrim = "VoxelScene"
    metersPerUnit = {meters_per_unit}
    upAxis = "{up_axis}"
    doc = "Voxel Instancer with Per-Color Materials (Unreal Compatible)"
)

def Xform "VoxelScene" (
    kind = "assembly"
)
{{
    # Rotate 90 degrees around X axis and scale 100x
    float3 xformOp:rotateXYZ = (90, 0, 0)
    float3 xformOp:scale = (100, 100, 100)
    uniform token[] xformOpOrder = ["xformOp:rotateXYZ", "xformOp:scale"]

    def Scope "Materials"
    {{{materials_content}
    }}

    def Scope "Prototypes" (
        kind = "subcomponent"
    )
    {{
        {prototypes_visibility}
{prototypes_content}
    }}

    def PointInstancer "VoxelInstancer"
    {{
        float3[] extent = {extent_str}
        int[] protoIndices = [{proto_indices_str}]
        rel prototypes = [
            {prototype_refs_str}
        ]
        point3f[] positions = [
            {positions_str}
        ]
        quath[] orientations = [{orientations_str}]
        float3[] scales = [{scales_str}]
    }}
}}
'''


def generate_geom_points_usd(
    positions: List[Tuple[float, float, float]],
    colors: List[Tuple[float, float, float]],
    scale: float,
    up_axis: str,
    meters_per_unit: float,
) -> str:
    """
    Generate USD with GeomPoints - simplest approach, works in most renderers.
    Each point has position, color, and width.
    """
    # Calculate extent
    pos_array = np.array(positions)
    min_pt = pos_array.min(axis=0) - scale/2
    max_pt = pos_array.max(axis=0) + scale/2
    extent_str = f"[({min_pt[0]:.4f}, {min_pt[1]:.4f}, {min_pt[2]:.4f}), ({max_pt[0]:.4f}, {max_pt[1]:.4f}, {max_pt[2]:.4f})]"

    # Format arrays
    positions_str = format_vec3_array(positions)
    colors_str = format_vec3_array(colors)
    # Width for each point (diameter)
    widths_str = ", ".join([f"{scale:.6f}"] * len(positions))

    return f'''#usda 1.0
(
    defaultPrim = "VoxelScene"
    metersPerUnit = {meters_per_unit}
    upAxis = "{up_axis}"
    doc = "Voxel Points with Per-Point Colors"
)

def Xform "VoxelScene" (
    kind = "assembly"
)
{{
    # Rotate 90 degrees around X axis and scale 100x
    float3 xformOp:rotateXYZ = (90, 0, 0)
    float3 xformOp:scale = (100, 100, 100)
    uniform token[] xformOpOrder = ["xformOp:rotateXYZ", "xformOp:scale"]

    def Points "VoxelPoints"
    {{
        float3[] extent = {extent_str}
        point3f[] points = [
            {positions_str}
        ]
        float[] widths = [{widths_str}]
        color3f[] primvars:displayColor = [
            {colors_str}
        ] (
            interpolation = "vertex"
        )
    }}
}}
'''


def generate_vertex_color_instancer_usd(
    positions: List[Tuple[float, float, float]],
    colors: List[Tuple[float, float, float]],
    scale: float,
    up_axis: str,
    meters_per_unit: float,
) -> str:
    """
    Generate USD with single Cube prototype and per-instance vertex colors.
    Uses primvars:displayColor with 'varying' interpolation on the PointInstancer.
    """
    # Calculate extent
    pos_array = np.array(positions)
    min_pt = pos_array.min(axis=0) - scale/2
    max_pt = pos_array.max(axis=0) + scale/2
    extent_str = f"[({min_pt[0]:.4f}, {min_pt[1]:.4f}, {min_pt[2]:.4f}), ({max_pt[0]:.4f}, {max_pt[1]:.4f}, {max_pt[2]:.4f})]"

    half_scale = scale / 2.0

    # Format arrays
    positions_str = format_vec3_array(positions)
    colors_str = format_vec3_array(colors)
    proto_indices_str = ", ".join(["0"] * len(positions))
    orientations_str = ", ".join(["(1, 0, 0, 0)"] * len(positions))
    scales_str = ", ".join([f"({half_scale:.6f}, {half_scale:.6f}, {half_scale:.6f})"] * len(positions))
    ids_str = ", ".join(map(str, range(len(positions))))

    return f'''#usda 1.0
(
    defaultPrim = "VoxelScene"
    metersPerUnit = {meters_per_unit}
    upAxis = "{up_axis}"
    doc = "Voxel Instancer with Per-Instance Vertex Colors"
)

def Xform "VoxelScene" (
    kind = "assembly"
)
{{
    # Rotate 90 degrees around X axis and scale 100x
    float3 xformOp:rotateXYZ = (90, 0, 0)
    float3 xformOp:scale = (100, 100, 100)
    uniform token[] xformOpOrder = ["xformOp:rotateXYZ", "xformOp:scale"]

    def Scope "Materials"
    {{
        def Material "VertexColorMaterial"
        {{
            token outputs:surface.connect = </VoxelScene/Materials/VertexColorMaterial/PBRShader.outputs:surface>

            def Shader "PBRShader"
            {{
                uniform token info:id = "UsdPreviewSurface"
                # Connect diffuse color to displayColor primvar reader
                color3f inputs:diffuseColor.connect = </VoxelScene/Materials/VertexColorMaterial/DisplayColorReader.outputs:result>
                float inputs:roughness = 0.5
                float inputs:metallic = 0.0
                token outputs:surface
            }}

            def Shader "DisplayColorReader"
            {{
                uniform token info:id = "UsdPrimvarReader_float3"
                string inputs:varname = "displayColor"
                float3 outputs:result
            }}
        }}
    }}

    def Scope "Prototypes"
    {{
        def Mesh "Cube" (
            prepend apiSchemas = ["MaterialBindingAPI"]
        )
        {{
            rel material:binding = </VoxelScene/Materials/VertexColorMaterial>
            uniform token subdivisionScheme = "none"
            point3f[] points = [
                (-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1),
                (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)
            ]
            int[] faceVertexCounts = [4, 4, 4, 4, 4, 4]
            int[] faceVertexIndices = [
                0, 3, 2, 1, 4, 5, 6, 7,
                0, 1, 5, 4, 2, 3, 7, 6,
                0, 4, 7, 3, 1, 2, 6, 5
            ]
            normal3f[] normals = [
                (0, 0, -1), (0, 0, -1), (0, 0, -1), (0, 0, -1),
                (0, 0, 1), (0, 0, 1), (0, 0, 1), (0, 0, 1),
                (0, -1, 0), (0, -1, 0), (0, -1, 0), (0, -1, 0),
                (0, 1, 0), (0, 1, 0), (0, 1, 0), (0, 1, 0),
                (-1, 0, 0), (-1, 0, 0), (-1, 0, 0), (-1, 0, 0),
                (1, 0, 0), (1, 0, 0), (1, 0, 0), (1, 0, 0)
            ] (
                interpolation = "faceVarying"
            )
        }}
    }}

    def PointInstancer "VoxelInstancer"
    {{
        float3[] extent = {extent_str}
        int64[] ids = [{ids_str}]
        int[] protoIndices = [{proto_indices_str}]
        rel prototypes = </VoxelScene/Prototypes/Cube>

        point3f[] positions = [
            {positions_str}
        ]
        quath[] orientations = [{orientations_str}]
        float3[] scales = [{scales_str}]

        # Per-instance colors
        color3f[] primvars:displayColor = [
            {colors_str}
        ] (
            interpolation = "varying"
        )
    }}
}}
'''


def generate_instancer_usd(
    positions: List[Tuple[float, float, float]],
    colors: List[Tuple[float, float, float]],
    scale: float,
    up_axis: str,
    meters_per_unit: float,
    cube_style: str
) -> str:
    """Generate USD file with PointInstancer and displayColor (may not work in all renderers)."""

    # Calculate extent
    if positions:
        pos_array = np.array(positions)
        min_pt = pos_array.min(axis=0) - scale/2
        max_pt = pos_array.max(axis=0) + scale/2
        extent_str = f"[({min_pt[0]:.4f}, {min_pt[1]:.4f}, {min_pt[2]:.4f}), ({max_pt[0]:.4f}, {max_pt[1]:.4f}, {max_pt[2]:.4f})]"
    else:
        extent_str = "[(0, 0, 0), (1, 1, 1)]"

    # Format arrays
    positions_str = format_vec3_array(positions)
    colors_str = format_vec3_array(colors)

    # All instances use the same prototype (index 0)
    proto_indices = ", ".join(["0"] * len(positions))

    # Generate orientations (identity quaternion for all)
    # Quaternion format: (w, x, y, z) = (1, 0, 0, 0) for no rotation
    orientations_str = ", ".join(["(1, 0, 0, 0)"] * len(positions))

    # Generate scales (uniform for all)
    half_scale = scale / 2.0
    scales_str = ", ".join([f"({half_scale:.6f}, {half_scale:.6f}, {half_scale:.6f})"] * len(positions))

    # Generate prototype mesh based on style
    if cube_style == "beveled":
        prototype_mesh = generate_beveled_cube_mesh()
    elif cube_style == "rounded":
        prototype_mesh = generate_rounded_cube_mesh()
    else:
        prototype_mesh = generate_cube_mesh()

    return f'''#usda 1.0
(
    defaultPrim = "VoxelScene"
    metersPerUnit = {meters_per_unit}
    upAxis = "{up_axis}"
    doc = "Voxel Point Instancer - GPU Instanced Rendering"
)

def Xform "VoxelScene" (
    kind = "assembly"
)
{{
    # Prototype definitions (referenced by instancer)
    def Scope "Prototypes"
    {{
{prototype_mesh}
    }}

    # Point Instancer - the magic of USD instancing
    def PointInstancer "VoxelInstancer"
    {{
        # Extent for culling
        float3[] extent = {extent_str}

        # Which prototype each instance uses (all use 0 = VoxelCube)
        int[] protoIndices = [{proto_indices}]

        # Reference to prototype
        rel prototypes = </VoxelScene/Prototypes/VoxelCube>

        # Per-instance positions (center of each voxel)
        point3f[] positions = [
            {positions_str}
        ]

        # Per-instance orientations (identity = no rotation)
        quath[] orientations = [{orientations_str}]

        # Per-instance scales (half-extent in each direction)
        float3[] scales = [{scales_str}]

        # Per-instance colors (the key feature!)
        color3f[] primvars:displayColor = [
            {colors_str}
        ] (
            interpolation = "varying"
        )
    }}
}}
'''


def generate_cube_mesh() -> str:
    """Generate a unit cube mesh prototype (1x1x1 centered at origin)."""
    # Unit cube vertices (-0.5 to 0.5)
    vertices = [
        (-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1),  # front face
        (-1, -1,  1), (1, -1,  1), (1, 1,  1), (-1, 1,  1),  # back face
    ]

    # Face indices (quads, CCW winding)
    faces = [
        (0, 3, 2, 1),  # front (-Z)
        (4, 5, 6, 7),  # back (+Z)
        (0, 1, 5, 4),  # bottom (-Y)
        (2, 3, 7, 6),  # top (+Y)
        (0, 4, 7, 3),  # left (-X)
        (1, 2, 6, 5),  # right (+X)
    ]

    # Normals for each face
    normals = [
        (0, 0, -1), (0, 0, 1),
        (0, -1, 0), (0, 1, 0),
        (-1, 0, 0), (1, 0, 0),
    ]

    points_str = ", ".join([f"({v[0]}, {v[1]}, {v[2]})" for v in vertices])
    face_counts = ", ".join(["4"] * len(faces))
    face_indices = ", ".join([", ".join(map(str, f)) for f in faces])

    # Expand normals for each vertex of each face
    expanded_normals = []
    for i, face in enumerate(faces):
        for _ in range(4):
            expanded_normals.append(normals[i])
    normals_str = ", ".join([f"({n[0]}, {n[1]}, {n[2]})" for n in expanded_normals])

    return f'''        def Mesh "VoxelCube" (
            prepend apiSchemas = ["MaterialBindingAPI"]
        )
        {{
            uniform token subdivisionScheme = "none"
            point3f[] points = [{points_str}]
            int[] faceVertexCounts = [{face_counts}]
            int[] faceVertexIndices = [{face_indices}]
            normal3f[] normals = [{normals_str}] (
                interpolation = "faceVarying"
            )
        }}'''


def generate_beveled_cube_mesh() -> str:
    """Generate a beveled cube mesh for a softer voxel look."""
    # Beveled cube has chamfered edges
    b = 0.15  # bevel amount
    s = 1.0   # size

    # Vertices with beveled corners
    vertices = [
        # Front face corners (beveled)
        (-s+b, -s, -s+b), (s-b, -s, -s+b), (s, -s+b, -s+b), (s, s-b, -s+b),
        (s-b, s, -s+b), (-s+b, s, -s+b), (-s, s-b, -s+b), (-s, -s+b, -s+b),
        # Back face corners (beveled)
        (-s+b, -s, s-b), (s-b, -s, s-b), (s, -s+b, s-b), (s, s-b, s-b),
        (s-b, s, s-b), (-s+b, s, s-b), (-s, s-b, s-b), (-s, -s+b, s-b),
        # Edge midpoints
        (-s+b, -s+b, -s), (s-b, -s+b, -s), (s-b, s-b, -s), (-s+b, s-b, -s),
        (-s+b, -s+b, s), (s-b, -s+b, s), (s-b, s-b, s), (-s+b, s-b, s),
    ]

    points_str = ", ".join([f"({v[0]:.4f}, {v[1]:.4f}, {v[2]:.4f})" for v in vertices])

    # Simplified faces (just use the basic cube for now, beveling would need more faces)
    return f'''        def Mesh "VoxelCube" (
            prepend apiSchemas = ["MaterialBindingAPI"]
        )
        {{
            uniform token subdivisionScheme = "none"
            point3f[] points = [
                (-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1),
                (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)
            ]
            int[] faceVertexCounts = [4, 4, 4, 4, 4, 4]
            int[] faceVertexIndices = [
                0, 3, 2, 1,
                4, 5, 6, 7,
                0, 1, 5, 4,
                2, 3, 7, 6,
                0, 4, 7, 3,
                1, 2, 6, 5
            ]
        }}'''


def generate_rounded_cube_mesh() -> str:
    """Generate a rounded cube mesh (sphere-ish) for organic look."""
    # Use a subdivided cube for rounded appearance
    return f'''        def Mesh "VoxelCube" (
            prepend apiSchemas = ["MaterialBindingAPI"]
        )
        {{
            uniform token subdivisionScheme = "catmullClark"
            int subdivisionLevel = 2
            point3f[] points = [
                (-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1),
                (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)
            ]
            int[] faceVertexCounts = [4, 4, 4, 4, 4, 4]
            int[] faceVertexIndices = [
                0, 3, 2, 1,
                4, 5, 6, 7,
                0, 1, 5, 4,
                2, 3, 7, 6,
                0, 4, 7, 3,
                1, 2, 6, 5
            ]
        }}'''


def format_vec3_array(arr: List[Tuple[float, float, float]], precision: int = 6) -> str:
    """Format a list of 3D vectors for USD."""
    lines = []
    for i in range(0, len(arr), 10):  # 10 items per line
        chunk = arr[i:i+10]
        line = ", ".join([f"({v[0]:.{precision}f}, {v[1]:.{precision}f}, {v[2]:.{precision}f})" for v in chunk])
        lines.append(line)
    return ",\n            ".join(lines)


def export_usd_instanced_with_materials(
    voxels: Dict[Tuple[int, int, int], Tuple[int, int, int]],
    output_path: str,
    resolution: float = 0.1,
    origin: np.ndarray = None,
    up_axis: str = "Z",
    meters_per_unit: float = 0.01,
    roughness: float = 0.5,
    metallic: float = 0.0,
) -> Dict[str, str]:
    """
    Export voxels as USD with per-color materials (alternative approach).

    Groups voxels by color and creates separate instancers per color,
    each with its own material. Better for material-based rendering.

    Args:
        voxels: Dict mapping (x,y,z) grid position to (r,g,b) color
        output_path: Output .usd file path
        resolution: Voxel size in world units
        origin: World origin offset
        up_axis: Scene up axis
        meters_per_unit: Scene scale
        roughness: Material roughness (0-1)
        metallic: Material metallic (0-1)

    Returns:
        Dict with paths to generated files
    """
    if origin is None:
        origin = np.zeros(3)

    # Ensure .usd extension
    base, ext = os.path.splitext(output_path)
    if ext.lower() not in ('.usd', '.usda', '.usdc'):
        output_path = base + '.usd'

    output_dir = os.path.dirname(output_path) or '.'
    os.makedirs(output_dir, exist_ok=True)

    # Group voxels by color
    color_groups: Dict[Tuple[int, int, int], List[Tuple[float, float, float]]] = {}

    for (gx, gy, gz), color in voxels.items():
        if color not in color_groups:
            color_groups[color] = []
        # World position
        wx = origin[0] + (gx + 0.5) * resolution
        wy = origin[1] + (gy + 0.5) * resolution
        wz = origin[2] + (gz + 0.5) * resolution
        color_groups[color].append((wx, wy, wz))

    # Generate USD content
    usd_content = generate_multi_material_usd(
        color_groups=color_groups,
        scale=resolution,
        up_axis=up_axis,
        meters_per_unit=meters_per_unit,
        roughness=roughness,
        metallic=metallic
    )

    with open(output_path, 'w') as f:
        f.write(usd_content)

    print(f"Exported USD (Multi-Material Instancer): {output_path}")
    print(f"  Total instances: {len(voxels):,}")
    print(f"  Unique colors: {len(color_groups)}")
    print(f"  Resolution: {resolution}")

    return {'usd': output_path}


def generate_multi_material_usd(
    color_groups: Dict[Tuple[int, int, int], List[Tuple[float, float, float]]],
    scale: float,
    up_axis: str,
    meters_per_unit: float,
    roughness: float,
    metallic: float
) -> str:
    """Generate USD with multiple materials and instancers."""

    # Calculate overall extent
    all_positions = []
    for positions in color_groups.values():
        all_positions.extend(positions)

    if all_positions:
        pos_array = np.array(all_positions)
        min_pt = pos_array.min(axis=0) - scale/2
        max_pt = pos_array.max(axis=0) + scale/2
    else:
        min_pt = np.zeros(3)
        max_pt = np.ones(3)

    # Generate materials
    materials_content = ""
    for i, color in enumerate(color_groups.keys()):
        r, g, b = color[0]/255.0, color[1]/255.0, color[2]/255.0
        materials_content += f'''
        def Material "Material_{i}"
        {{
            token outputs:surface.connect = </VoxelScene/Materials/Material_{i}/PBRShader.outputs:surface>

            def Shader "PBRShader"
            {{
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor = ({r:.4f}, {g:.4f}, {b:.4f})
                float inputs:roughness = {roughness}
                float inputs:metallic = {metallic}
                token outputs:surface
            }}
        }}
'''

    # Generate instancers for each color
    instancers_content = ""
    half_scale = scale / 2.0

    for i, (color, positions) in enumerate(color_groups.items()):
        positions_str = format_vec3_array(positions)
        proto_indices = ", ".join(["0"] * len(positions))
        orientations_str = ", ".join(["(1, 0, 0, 0)"] * len(positions))
        scales_str = ", ".join([f"({half_scale:.6f}, {half_scale:.6f}, {half_scale:.6f})"] * len(positions))

        # Local extent for this instancer
        if positions:
            pos_arr = np.array(positions)
            local_min = pos_arr.min(axis=0) - scale/2
            local_max = pos_arr.max(axis=0) + scale/2
            extent_str = f"[({local_min[0]:.4f}, {local_min[1]:.4f}, {local_min[2]:.4f}), ({local_max[0]:.4f}, {local_max[1]:.4f}, {local_max[2]:.4f})]"
        else:
            extent_str = "[(0, 0, 0), (1, 1, 1)]"

        instancers_content += f'''
        def PointInstancer "ColorGroup_{i}" (
            prepend apiSchemas = ["MaterialBindingAPI"]
        )
        {{
            rel material:binding = </VoxelScene/Materials/Material_{i}>
            float3[] extent = {extent_str}
            int[] protoIndices = [{proto_indices}]
            rel prototypes = </VoxelScene/Prototypes/VoxelCube>
            point3f[] positions = [
                {positions_str}
            ]
            quath[] orientations = [{orientations_str}]
            float3[] scales = [{scales_str}]
        }}
'''

    return f'''#usda 1.0
(
    defaultPrim = "VoxelScene"
    metersPerUnit = {meters_per_unit}
    upAxis = "{up_axis}"
    doc = "Voxel Multi-Material Instancer - Per-Color Materials"
)

def Xform "VoxelScene" (
    kind = "assembly"
)
{{
    def Scope "Materials"
    {{{materials_content}
    }}

    def Scope "Prototypes"
    {{
        def Mesh "VoxelCube"
        {{
            uniform token subdivisionScheme = "none"
            point3f[] points = [
                (-1, -1, -1), (-1, 1, -1), (1, 1, -1), (1, -1, -1),
                (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1),
                (-1, -1, -1), (1, -1, -1), (1, -1, 1), (-1, -1, 1),
                (-1, 1, -1), (-1, 1, 1), (1, 1, 1), (1, 1, -1),
                (-1, -1, -1), (-1, -1, 1), (-1, 1, 1), (-1, 1, -1),
                (1, -1, -1), (1, 1, -1), (1, 1, 1), (1, -1, 1)
            ]
            int[] faceVertexCounts = [4, 4, 4, 4, 4, 4]
            int[] faceVertexIndices = [
                0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11,
                12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23
            ]
            normal3f[] normals = [
                (0, 0, -1), (0, 0, -1), (0, 0, -1), (0, 0, -1),
                (0, 0, 1), (0, 0, 1), (0, 0, 1), (0, 0, 1),
                (0, -1, 0), (0, -1, 0), (0, -1, 0), (0, -1, 0),
                (0, 1, 0), (0, 1, 0), (0, 1, 0), (0, 1, 0),
                (-1, 0, 0), (-1, 0, 0), (-1, 0, 0), (-1, 0, 0),
                (1, 0, 0), (1, 0, 0), (1, 0, 0), (1, 0, 0)
            ] (
                interpolation = "faceVarying"
            )
        }}
    }}

    def Scope "Instances"
    {{{instancers_content}
    }}
}}
'''


if __name__ == "__main__":
    # Test with sample voxels
    test_voxels = {}

    # Create a colorful test pattern
    for x in range(10):
        for y in range(10):
            for z in range(10):
                r = int(x * 25)
                g = int(y * 25)
                b = int(z * 25)
                test_voxels[(x, y, z)] = (r, g, b)

    print(f"Testing with {len(test_voxels)} voxels...")

    # Test single instancer with displayColor
    export_usd_instanced(
        test_voxels,
        "test_output/test_instanced.usda",
        resolution=0.1
    )

    # Test multi-material instancer
    export_usd_instanced_with_materials(
        test_voxels,
        "test_output/test_instanced_materials.usda",
        resolution=0.1
    )
