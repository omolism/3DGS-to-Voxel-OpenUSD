"""
USD Exporter with UV Support for Texture-Based Styling
=======================================================
Supports two UV modes:
1. Color Atlas - Each color maps to a UV coordinate (for color-based style transfer)
2. Triplanar - UV based on world position (for spatially continuous textures)
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
import os
import zipfile
import shutil
from PIL import Image

from greedy_mesh import GreedyMeshResult, MergedBox, save_color_atlas


def export_usd_with_texture(
    mesh_result: GreedyMeshResult,
    output_path: str,
    texture_name: str = None,
    up_axis: str = "Z",
    meters_per_unit: float = 0.01
) -> Dict[str, str]:
    """
    Export greedy mesh to USD with UV-mapped texture.

    Args:
        mesh_result: GreedyMeshResult from greedy_mesh()
        output_path: Output .usd file path
        texture_name: Name of the color atlas texture (default: based on output name)
        up_axis: Scene up axis
        meters_per_unit: Scene scale

    Returns:
        Dict with paths to generated files
    """
    # Ensure .usd extension (generic, works as ASCII)
    base, ext = os.path.splitext(output_path)
    if ext.lower() not in ('.usd', '.usda', '.usdc'):
        output_path = base + '.usd'

    output_dir = os.path.dirname(output_path) or '.'
    os.makedirs(output_dir, exist_ok=True)

    # Auto-generate texture name based on output file name
    if texture_name is None:
        output_basename = os.path.splitext(os.path.basename(output_path))[0]
        texture_name = f"{output_basename}_atlas.png"

    # Generate texture atlas
    texture_path = os.path.join(output_dir, texture_name)
    save_color_atlas(mesh_result.unique_colors, texture_path)

    # Generate USD
    usd_content = generate_usd_header(up_axis, meters_per_unit)
    usd_content += generate_textured_material(texture_name)
    usd_content += generate_merged_geometry(mesh_result)
    usd_content += "\n}\n"

    with open(output_path, 'w') as f:
        f.write(usd_content)

    print(f"Exported USD: {output_path}")
    print(f"  Boxes: {mesh_result.merged_box_count:,}")
    print(f"  Texture: {texture_path}")

    return {
        'usd': output_path,
        'texture': texture_path
    }


def generate_usd_header(up_axis: str, meters_per_unit: float) -> str:
    """Generate USD file header"""
    return f'''#usda 1.0
(
    defaultPrim = "VoxelScene"
    metersPerUnit = {meters_per_unit}
    upAxis = "{up_axis}"
    doc = "Greedy Meshed Voxels with UV Atlas - Style Transfer Ready"
)

def Xform "VoxelScene" (
    kind = "assembly"
)
{{
'''


def generate_textured_material(texture_name: str) -> str:
    """Generate USD material with texture reference"""
    return f'''
    def Scope "Materials"
    {{
        def Material "VoxelMaterial"
        {{
            token outputs:surface.connect = </VoxelScene/Materials/VoxelMaterial/PBRShader.outputs:surface>

            def Shader "PBRShader"
            {{
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor.connect = </VoxelScene/Materials/VoxelMaterial/DiffuseTexture.outputs:rgb>
                float inputs:metallic = 0.0
                float inputs:roughness = 0.5
                token outputs:surface
            }}

            def Shader "DiffuseTexture"
            {{
                uniform token info:id = "UsdUVTexture"
                asset inputs:file = @{texture_name}@
                float2 inputs:st.connect = </VoxelScene/Materials/VoxelMaterial/UVReader.outputs:result>
                token inputs:wrapS = "clamp"
                token inputs:wrapT = "clamp"
                float3 outputs:rgb
            }}

            def Shader "UVReader"
            {{
                uniform token info:id = "UsdPrimvarReader_float2"
                string inputs:varname = "st"
                float2 outputs:result
            }}
        }}
    }}

'''


def generate_merged_geometry(mesh_result: GreedyMeshResult, cull_hidden: bool = True) -> str:
    """Generate merged box geometry with UVs and optional hidden face culling.

    Args:
        mesh_result: GreedyMeshResult from greedy_mesh()
        cull_hidden: If True, skip faces that are adjacent to other boxes (internal faces)
    """
    resolution = mesh_result.resolution
    origin = mesh_result.origin
    color_to_uv = mesh_result.color_to_uv

    all_points = []
    all_normals = []
    all_uvs = []
    all_face_counts = []
    all_face_indices = []

    # Build spatial lookup for hidden face culling
    # Maps grid positions to boxes that occupy them
    occupied_faces = {}  # (position, direction) -> True if face should be hidden

    if cull_hidden:
        # First pass: collect all face positions from all boxes
        box_faces = []  # List of (box_index, face_direction, face_positions_set)

        for box_idx, box in enumerate(mesh_result.boxes):
            min_x, min_y, min_z = box.min_pos
            max_x, max_y, max_z = box.max_pos

            # -Z face (z = min_z, all x,y in range)
            face_positions = frozenset((x, y, min_z) for x in range(min_x, max_x+1) for y in range(min_y, max_y+1))
            box_faces.append((box_idx, '-z', face_positions, (0, 0, -1)))

            # +Z face (z = max_z, all x,y in range)
            face_positions = frozenset((x, y, max_z) for x in range(min_x, max_x+1) for y in range(min_y, max_y+1))
            box_faces.append((box_idx, '+z', face_positions, (0, 0, 1)))

            # -Y face (y = min_y, all x,z in range)
            face_positions = frozenset((x, min_y, z) for x in range(min_x, max_x+1) for z in range(min_z, max_z+1))
            box_faces.append((box_idx, '-y', face_positions, (0, -1, 0)))

            # +Y face (y = max_y, all x,z in range)
            face_positions = frozenset((x, max_y, z) for x in range(min_x, max_x+1) for z in range(min_z, max_z+1))
            box_faces.append((box_idx, '+y', face_positions, (0, 1, 0)))

            # -X face (x = min_x, all y,z in range)
            face_positions = frozenset((min_x, y, z) for y in range(min_y, max_y+1) for z in range(min_z, max_z+1))
            box_faces.append((box_idx, '-x', face_positions, (-1, 0, 0)))

            # +X face (x = max_x, all y,z in range)
            face_positions = frozenset((max_x, y, z) for y in range(min_y, max_y+1) for z in range(min_z, max_z+1))
            box_faces.append((box_idx, '+x', face_positions, (1, 0, 0)))

        # Check for adjacent faces (faces that touch and should both be hidden)
        opposite_dirs = {'-z': '+z', '+z': '-z', '-y': '+y', '+y': '-y', '-x': '+x', '+x': '-x'}
        offset_for_dir = {'-z': (0, 0, -1), '+z': (0, 0, 1), '-y': (0, -1, 0), '+y': (0, 1, 0), '-x': (-1, 0, 0), '+x': (1, 0, 0)}

        for i, (box_i, dir_i, positions_i, _) in enumerate(box_faces):
            # Get neighboring positions (shift by direction)
            dx, dy, dz = offset_for_dir[dir_i]
            neighbor_positions = frozenset((x+dx, y+dy, z+dz) for x, y, z in positions_i)

            # Check if any other box's opposite face matches these positions
            opp_dir = opposite_dirs[dir_i]
            for j, (box_j, dir_j, positions_j, _) in enumerate(box_faces):
                if box_i == box_j:
                    continue
                if dir_j == opp_dir and positions_j == neighbor_positions:
                    # These two faces are adjacent - mark both as hidden
                    occupied_faces[(box_i, dir_i)] = True
                    occupied_faces[(box_j, dir_j)] = True

    # Box face definitions
    # Each face: 4 vertex indices, normal, direction key
    face_defs = [
        # -Z face (front)
        {'verts': [0, 2, 3, 1], 'normal': (0, 0, -1), 'dir': '-z'},
        # +Z face (back)
        {'verts': [4, 5, 7, 6], 'normal': (0, 0, 1), 'dir': '+z'},
        # -Y face (bottom)
        {'verts': [0, 1, 5, 4], 'normal': (0, -1, 0), 'dir': '-y'},
        # +Y face (top)
        {'verts': [2, 6, 7, 3], 'normal': (0, 1, 0), 'dir': '+y'},
        # -X face (left)
        {'verts': [0, 4, 6, 2], 'normal': (-1, 0, 0), 'dir': '-x'},
        # +X face (right)
        {'verts': [1, 3, 7, 5], 'normal': (1, 0, 0), 'dir': '+x'},
    ]

    faces_culled = 0
    for box_idx, box in enumerate(mesh_result.boxes):
        # Calculate world-space corners
        min_world = (
            origin[0] + box.min_pos[0] * resolution,
            origin[1] + box.min_pos[1] * resolution,
            origin[2] + box.min_pos[2] * resolution
        )
        max_world = (
            origin[0] + (box.max_pos[0] + 1) * resolution,
            origin[1] + (box.max_pos[1] + 1) * resolution,
            origin[2] + (box.max_pos[2] + 1) * resolution
        )

        # 8 corners of the box
        corners = [
            (min_world[0], min_world[1], min_world[2]),  # 0
            (max_world[0], min_world[1], min_world[2]),  # 1
            (min_world[0], max_world[1], min_world[2]),  # 2
            (max_world[0], max_world[1], min_world[2]),  # 3
            (min_world[0], min_world[1], max_world[2]),  # 4
            (max_world[0], min_world[1], max_world[2]),  # 5
            (min_world[0], max_world[1], max_world[2]),  # 6
            (max_world[0], max_world[1], max_world[2]),  # 7
        ]

        # Get UV for this color
        uv = color_to_uv.get(box.color, (0.5, 0.5))

        for face in face_defs:
            # Check if this face should be culled (hidden by adjacent box)
            if cull_hidden and (box_idx, face['dir']) in occupied_faces:
                faces_culled += 1
                continue

            # Add 4 vertices for this face
            face_base = len(all_points)

            for vi in face['verts']:
                all_points.append(corners[vi])
                all_normals.append(face['normal'])
                all_uvs.append(uv)  # Same UV for all vertices (solid color)

            # Add face indices
            all_face_counts.append(4)
            all_face_indices.extend([face_base, face_base + 1, face_base + 2, face_base + 3])

    if cull_hidden and faces_culled > 0:
        total_faces = len(mesh_result.boxes) * 6
        print(f"  Hidden faces culled: {faces_culled} of {total_faces} ({faces_culled*100//total_faces}% reduction)")

    # Format for USD
    points_str = ",\n                ".join(
        [f"({p[0]:.4f}, {p[1]:.4f}, {p[2]:.4f})" for p in all_points]
    )
    normals_str = ",\n                ".join(
        [f"({n[0]:.4f}, {n[1]:.4f}, {n[2]:.4f})" for n in all_normals]
    )
    uvs_str = ",\n                ".join(
        [f"({uv[0]:.4f}, {uv[1]:.4f})" for uv in all_uvs]
    )
    face_counts_str = ", ".join(map(str, all_face_counts))
    face_indices_str = ", ".join(map(str, all_face_indices))

    # Calculate extent
    if all_points:
        pts = np.array(all_points)
        min_pt, max_pt = pts.min(axis=0), pts.max(axis=0)
        extent_str = f"[({min_pt[0]:.4f}, {min_pt[1]:.4f}, {min_pt[2]:.4f}), ({max_pt[0]:.4f}, {max_pt[1]:.4f}, {max_pt[2]:.4f})]"
    else:
        extent_str = "[(0, 0, 0), (0, 0, 0)]"

    return f'''
    def Mesh "VoxelMesh" (
        prepend apiSchemas = ["MaterialBindingAPI"]
    )
    {{
        rel material:binding = </VoxelScene/Materials/VoxelMaterial>
        float3[] extent = {extent_str}
        int[] faceVertexCounts = [{face_counts_str}]
        int[] faceVertexIndices = [{face_indices_str}]
        point3f[] points = [
            {points_str}
        ]
        normal3f[] normals = [
            {normals_str}
        ]
        texCoord2f[] primvars:st = [
            {uvs_str}
        ] (
            interpolation = "vertex"
        )
        uniform token subdivisionScheme = "none"
    }}
'''


# ============ Alternative: Per-Color Meshes (No Texture) ============

def export_usd_vertex_colors(
    mesh_result: GreedyMeshResult,
    output_path: str,
    up_axis: str = "Z"
) -> str:
    """
    Export with vertex colors (no texture).
    Simpler but doesn't support texture replacement.
    """
    # Ensure .usd extension
    base, ext = os.path.splitext(output_path)
    if ext.lower() not in ('.usd', '.usda', '.usdc'):
        output_path = base + '.usd'

    output_dir = os.path.dirname(output_path) or '.'
    os.makedirs(output_dir, exist_ok=True)

    resolution = mesh_result.resolution
    origin = mesh_result.origin

    # Group boxes by color
    color_groups: Dict[Tuple[int, int, int], List[MergedBox]] = {}
    for box in mesh_result.boxes:
        if box.color not in color_groups:
            color_groups[box.color] = []
        color_groups[box.color].append(box)

    usd_content = f'''#usda 1.0
(
    defaultPrim = "VoxelScene"
    metersPerUnit = 0.01
    upAxis = "{up_axis}"
)

def Xform "VoxelScene" (
    kind = "assembly"
)
{{
    def Scope "Materials"
    {{
'''

    # Generate materials
    for i, color in enumerate(color_groups.keys()):
        r, g, b = color[0]/255, color[1]/255, color[2]/255
        usd_content += f'''
        def Material "Material_{i}"
        {{
            token outputs:surface.connect = </VoxelScene/Materials/Material_{i}/Shader.outputs:surface>
            def Shader "Shader"
            {{
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor = ({r:.4f}, {g:.4f}, {b:.4f})
                float inputs:roughness = 0.5
                token outputs:surface
            }}
        }}
'''

    usd_content += '    }\n\n    def Scope "Geometry"\n    {\n'

    # Generate geometry per color
    for color_idx, (color, boxes) in enumerate(color_groups.items()):
        all_points = []
        all_face_counts = []
        all_face_indices = []

        for box in boxes:
            min_w = (
                origin[0] + box.min_pos[0] * resolution,
                origin[1] + box.min_pos[1] * resolution,
                origin[2] + box.min_pos[2] * resolution
            )
            max_w = (
                origin[0] + (box.max_pos[0] + 1) * resolution,
                origin[1] + (box.max_pos[1] + 1) * resolution,
                origin[2] + (box.max_pos[2] + 1) * resolution
            )

            base = len(all_points)
            all_points.extend([
                (min_w[0], min_w[1], min_w[2]),
                (max_w[0], min_w[1], min_w[2]),
                (min_w[0], max_w[1], min_w[2]),
                (max_w[0], max_w[1], min_w[2]),
                (min_w[0], min_w[1], max_w[2]),
                (max_w[0], min_w[1], max_w[2]),
                (min_w[0], max_w[1], max_w[2]),
                (max_w[0], max_w[1], max_w[2]),
            ])

            faces = [
                [0, 2, 3, 1], [4, 5, 7, 6],
                [0, 1, 5, 4], [2, 6, 7, 3],
                [0, 4, 6, 2], [1, 3, 7, 5]
            ]
            for f in faces:
                all_face_counts.append(4)
                all_face_indices.extend([base + i for i in f])

        points_str = ", ".join([f"({p[0]:.4f}, {p[1]:.4f}, {p[2]:.4f})" for p in all_points])
        r, g, b = color[0]/255, color[1]/255, color[2]/255

        usd_content += f'''
        def Mesh "ColorGroup_{color_idx}" (
            prepend apiSchemas = ["MaterialBindingAPI"]
        )
        {{
            rel material:binding = </VoxelScene/Materials/Material_{color_idx}>
            int[] faceVertexCounts = [{", ".join(map(str, all_face_counts))}]
            int[] faceVertexIndices = [{", ".join(map(str, all_face_indices))}]
            point3f[] points = [{points_str}]
            color3f[] primvars:displayColor = [({r:.4f}, {g:.4f}, {b:.4f})]
            uniform token subdivisionScheme = "none"
        }}
'''

    usd_content += '    }\n}\n'

    with open(output_path, 'w') as f:
        f.write(usd_content)

    print(f"Exported USD (vertex colors): {output_path}")
    return output_path


def export_usdz(
    mesh_result: GreedyMeshResult,
    output_path: str,
    texture_name: str = "color_atlas.png"
) -> str:
    """
    Export as USDZ package (for iOS/AR).
    USDZ is a zip file containing USDC + textures.
    """
    if not output_path.endswith('.usdz'):
        output_path = output_path.rsplit('.', 1)[0] + '.usdz'

    output_dir = os.path.dirname(output_path) or '.'
    temp_dir = os.path.join(output_dir, '_usdz_temp')
    os.makedirs(temp_dir, exist_ok=True)

    try:
        # Export USDA first
        usda_path = os.path.join(temp_dir, 'model.usda')
        texture_path = os.path.join(temp_dir, texture_name)

        # Generate texture
        save_color_atlas(mesh_result.unique_colors, texture_path)

        # Generate USD content
        usd_content = generate_usd_header("Y", 0.01)  # USDZ typically uses Y-up
        usd_content += generate_textured_material(texture_name)
        usd_content += generate_merged_geometry(mesh_result)
        usd_content += "\n}\n"

        with open(usda_path, 'w') as f:
            f.write(usd_content)

        # Create USDZ (uncompressed zip)
        with zipfile.ZipFile(output_path, 'w', zipfile.ZIP_STORED) as zf:
            zf.write(usda_path, 'model.usda')
            zf.write(texture_path, texture_name)

        print(f"Exported USDZ: {output_path}")
        return output_path

    finally:
        # Cleanup temp
        shutil.rmtree(temp_dir, ignore_errors=True)


def export_usd_triplanar(
    mesh_result: GreedyMeshResult,
    output_path: str,
    texture_path: str = None,
    uv_scale: float = 1.0,
    up_axis: str = "Z",
    meters_per_unit: float = 0.01
) -> Dict[str, str]:
    """
    Export greedy mesh to USD with Triplanar UV mapping.

    UV is based on world position, allowing spatially continuous textures.
    Each face uses two world axes based on its normal direction:
    - X-facing faces: use Y,Z as UV
    - Y-facing faces: use X,Z as UV
    - Z-facing faces: use X,Y as UV

    Args:
        mesh_result: GreedyMeshResult from greedy_mesh()
        output_path: Output .usd file path
        texture_path: Optional existing texture to reference
        uv_scale: Scale factor for UV (1.0 = 1 unit = 1 texture repeat)
        up_axis: Scene up axis
        meters_per_unit: Scene scale

    Returns:
        Dict with paths to generated files
    """
    base, ext = os.path.splitext(output_path)
    if ext.lower() not in ('.usd', '.usda', '.usdc'):
        output_path = base + '.usd'

    output_dir = os.path.dirname(output_path) or '.'
    os.makedirs(output_dir, exist_ok=True)

    # Generate baked color texture if no texture provided
    if texture_path is None:
        output_basename = os.path.splitext(os.path.basename(output_path))[0]
        texture_name = f"{output_basename}_baked.png"
        texture_path = os.path.join(output_dir, texture_name)
        bake_triplanar_texture(mesh_result, texture_path, uv_scale)
    else:
        texture_name = os.path.basename(texture_path)

    # Generate USD content
    usd_content = generate_usd_header(up_axis, meters_per_unit)
    usd_content += generate_triplanar_material(texture_name)
    usd_content += generate_triplanar_geometry(mesh_result, uv_scale)
    usd_content += "\n}\n"

    with open(output_path, 'w') as f:
        f.write(usd_content)

    print(f"Exported USD (Triplanar): {output_path}")
    print(f"  Boxes: {mesh_result.merged_box_count:,}")
    print(f"  UV Scale: {uv_scale}")
    print(f"  Texture: {texture_path}")

    return {
        'usd': output_path,
        'texture': texture_path
    }


def generate_triplanar_material(texture_name: str) -> str:
    """Generate material with repeat wrapping for triplanar UV"""
    return f'''
    def Scope "Materials"
    {{
        def Material "VoxelMaterial"
        {{
            token outputs:surface.connect = </VoxelScene/Materials/VoxelMaterial/PBRShader.outputs:surface>

            def Shader "PBRShader"
            {{
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor.connect = </VoxelScene/Materials/VoxelMaterial/DiffuseTexture.outputs:rgb>
                float inputs:metallic = 0.0
                float inputs:roughness = 0.5
                token outputs:surface
            }}

            def Shader "DiffuseTexture"
            {{
                uniform token info:id = "UsdUVTexture"
                asset inputs:file = @{texture_name}@
                float2 inputs:st.connect = </VoxelScene/Materials/VoxelMaterial/UVReader.outputs:result>
                token inputs:wrapS = "repeat"
                token inputs:wrapT = "repeat"
                float3 outputs:rgb
            }}

            def Shader "UVReader"
            {{
                uniform token info:id = "UsdPrimvarReader_float2"
                string inputs:varname = "st"
                float2 outputs:result
            }}
        }}
    }}

'''


def generate_triplanar_geometry(mesh_result: GreedyMeshResult, uv_scale: float = 1.0, cull_hidden: bool = True) -> str:
    """
    Generate geometry with triplanar UV mapping.
    UV coordinates are derived from world position based on face normal.
    """
    resolution = mesh_result.resolution
    origin = mesh_result.origin

    all_points = []
    all_normals = []
    all_uvs = []
    all_face_counts = []
    all_face_indices = []

    # Build face culling lookup (reuse existing logic)
    occupied_faces = {}
    if cull_hidden:
        for box_idx, box in enumerate(mesh_result.boxes):
            min_x, min_y, min_z = box.min_pos
            max_x, max_y, max_z = box.max_pos

            face_data = [
                ('-z', frozenset((x, y, min_z) for x in range(min_x, max_x+1) for y in range(min_y, max_y+1)), (0, 0, -1)),
                ('+z', frozenset((x, y, max_z) for x in range(min_x, max_x+1) for y in range(min_y, max_y+1)), (0, 0, 1)),
                ('-y', frozenset((x, min_y, z) for x in range(min_x, max_x+1) for z in range(min_z, max_z+1)), (0, -1, 0)),
                ('+y', frozenset((x, max_y, z) for x in range(min_x, max_x+1) for z in range(min_z, max_z+1)), (0, 1, 0)),
                ('-x', frozenset((min_x, y, z) for y in range(min_y, max_y+1) for z in range(min_z, max_z+1)), (-1, 0, 0)),
                ('+x', frozenset((max_x, y, z) for y in range(min_y, max_y+1) for z in range(min_z, max_z+1)), (1, 0, 0)),
            ]

            for dir_key, positions, offset in face_data:
                dx, dy, dz = offset
                neighbor_positions = frozenset((x+dx, y+dy, z+dz) for x, y, z in positions)

                opposite = {'-z': '+z', '+z': '-z', '-y': '+y', '+y': '-y', '-x': '+x', '+x': '-x'}[dir_key]

                for other_idx, other_box in enumerate(mesh_result.boxes):
                    if other_idx == box_idx:
                        continue
                    other_min = other_box.min_pos
                    other_max = other_box.max_pos

                    # Check if this box's face matches neighbor's opposite face
                    if opposite == '+z':
                        other_positions = frozenset((x, y, other_box.min_pos[2]) for x in range(other_min[0], other_max[0]+1) for y in range(other_min[1], other_max[1]+1))
                    elif opposite == '-z':
                        other_positions = frozenset((x, y, other_box.max_pos[2]) for x in range(other_min[0], other_max[0]+1) for y in range(other_min[1], other_max[1]+1))
                    elif opposite == '+y':
                        other_positions = frozenset((x, other_box.min_pos[1], z) for x in range(other_min[0], other_max[0]+1) for z in range(other_min[2], other_max[2]+1))
                    elif opposite == '-y':
                        other_positions = frozenset((x, other_box.max_pos[1], z) for x in range(other_min[0], other_max[0]+1) for z in range(other_min[2], other_max[2]+1))
                    elif opposite == '+x':
                        other_positions = frozenset((other_box.min_pos[0], y, z) for y in range(other_min[1], other_max[1]+1) for z in range(other_min[2], other_max[2]+1))
                    elif opposite == '-x':
                        other_positions = frozenset((other_box.max_pos[0], y, z) for y in range(other_min[1], other_max[1]+1) for z in range(other_min[2], other_max[2]+1))

                    if other_positions == neighbor_positions:
                        occupied_faces[(box_idx, dir_key)] = True
                        break

    # Face definitions with triplanar UV axes
    # For each face normal direction, specify which world axes to use for U and V
    face_defs = [
        # -Z face: use X for U, Y for V
        {'verts': [0, 2, 3, 1], 'normal': (0, 0, -1), 'dir': '-z', 'u_axis': 0, 'v_axis': 1},
        # +Z face: use X for U, Y for V
        {'verts': [4, 5, 7, 6], 'normal': (0, 0, 1), 'dir': '+z', 'u_axis': 0, 'v_axis': 1},
        # -Y face: use X for U, Z for V
        {'verts': [0, 1, 5, 4], 'normal': (0, -1, 0), 'dir': '-y', 'u_axis': 0, 'v_axis': 2},
        # +Y face: use X for U, Z for V
        {'verts': [2, 6, 7, 3], 'normal': (0, 1, 0), 'dir': '+y', 'u_axis': 0, 'v_axis': 2},
        # -X face: use Y for U, Z for V
        {'verts': [0, 4, 6, 2], 'normal': (-1, 0, 0), 'dir': '-x', 'u_axis': 1, 'v_axis': 2},
        # +X face: use Y for U, Z for V
        {'verts': [1, 3, 7, 5], 'normal': (1, 0, 0), 'dir': '+x', 'u_axis': 1, 'v_axis': 2},
    ]

    faces_culled = 0
    for box_idx, box in enumerate(mesh_result.boxes):
        min_world = (
            origin[0] + box.min_pos[0] * resolution,
            origin[1] + box.min_pos[1] * resolution,
            origin[2] + box.min_pos[2] * resolution
        )
        max_world = (
            origin[0] + (box.max_pos[0] + 1) * resolution,
            origin[1] + (box.max_pos[1] + 1) * resolution,
            origin[2] + (box.max_pos[2] + 1) * resolution
        )

        corners = [
            (min_world[0], min_world[1], min_world[2]),
            (max_world[0], min_world[1], min_world[2]),
            (min_world[0], max_world[1], min_world[2]),
            (max_world[0], max_world[1], min_world[2]),
            (min_world[0], min_world[1], max_world[2]),
            (max_world[0], min_world[1], max_world[2]),
            (min_world[0], max_world[1], max_world[2]),
            (max_world[0], max_world[1], max_world[2]),
        ]

        for face in face_defs:
            if cull_hidden and (box_idx, face['dir']) in occupied_faces:
                faces_culled += 1
                continue

            face_base = len(all_points)
            u_axis = face['u_axis']
            v_axis = face['v_axis']

            for vi in face['verts']:
                corner = corners[vi]
                all_points.append(corner)
                all_normals.append(face['normal'])
                # Triplanar UV: use world position scaled
                u = corner[u_axis] * uv_scale
                v = corner[v_axis] * uv_scale
                all_uvs.append((u, v))

            all_face_counts.append(4)
            all_face_indices.extend([face_base, face_base + 1, face_base + 2, face_base + 3])

    if cull_hidden and faces_culled > 0:
        total_faces = len(mesh_result.boxes) * 6
        print(f"  Hidden faces culled: {faces_culled} of {total_faces} ({faces_culled*100//total_faces}% reduction)")

    # Format for USD
    points_str = ",\n                ".join([f"({p[0]:.4f}, {p[1]:.4f}, {p[2]:.4f})" for p in all_points])
    normals_str = ",\n                ".join([f"({n[0]:.4f}, {n[1]:.4f}, {n[2]:.4f})" for n in all_normals])
    uvs_str = ",\n                ".join([f"({uv[0]:.4f}, {uv[1]:.4f})" for uv in all_uvs])
    face_counts_str = ", ".join(map(str, all_face_counts))
    face_indices_str = ", ".join(map(str, all_face_indices))

    if all_points:
        pts = np.array(all_points)
        min_pt, max_pt = pts.min(axis=0), pts.max(axis=0)
        extent_str = f"[({min_pt[0]:.4f}, {min_pt[1]:.4f}, {min_pt[2]:.4f}), ({max_pt[0]:.4f}, {max_pt[1]:.4f}, {max_pt[2]:.4f})]"
    else:
        extent_str = "[(0, 0, 0), (0, 0, 0)]"

    return f'''
    def Mesh "VoxelMesh" (
        prepend apiSchemas = ["MaterialBindingAPI"]
    )
    {{
        rel material:binding = </VoxelScene/Materials/VoxelMaterial>
        float3[] extent = {extent_str}
        int[] faceVertexCounts = [{face_counts_str}]
        int[] faceVertexIndices = [{face_indices_str}]
        point3f[] points = [
            {points_str}
        ]
        normal3f[] normals = [
            {normals_str}
        ]
        texCoord2f[] primvars:st = [
            {uvs_str}
        ] (
            interpolation = "vertex"
        )
        uniform token subdivisionScheme = "none"
    }}
'''


def bake_triplanar_texture(
    mesh_result: GreedyMeshResult,
    output_path: str,
    uv_scale: float = 1.0,
    texture_size: int = 1024
) -> str:
    """
    Bake voxel colors into a texture that can be used with triplanar UV.
    Creates a simple color-position mapping texture.
    """
    # For triplanar, we create a texture where UV maps to color
    # This is a simplified bake - for production you'd want proper UV unwrapping

    # Get bounds to normalize positions
    all_positions = []
    for box in mesh_result.boxes:
        all_positions.append(box.min_pos)
        all_positions.append(box.max_pos)

    positions = np.array(all_positions)
    min_pos = positions.min(axis=0)
    max_pos = positions.max(axis=0)
    extent = max_pos - min_pos + 1

    # Create texture
    img = Image.new('RGB', (texture_size, texture_size), (128, 128, 128))
    pixels = img.load()

    # Simple approach: tile the texture with voxel colors
    # Each voxel's color fills a region based on its position
    for box in mesh_result.boxes:
        # Normalize position to 0-1
        center = np.array([(box.min_pos[i] + box.max_pos[i]) / 2.0 for i in range(3)])
        normalized = (center - min_pos) / (extent + 1e-6)

        # Map to texture coordinates (use XY for this simple bake)
        tx = int(normalized[0] * (texture_size - 1))
        ty = int(normalized[1] * (texture_size - 1))

        # Fill a small region
        size = max(1, texture_size // max(extent[0], extent[1], 1))
        for dx in range(-size//2, size//2 + 1):
            for dy in range(-size//2, size//2 + 1):
                px = min(max(0, tx + dx), texture_size - 1)
                py = min(max(0, ty + dy), texture_size - 1)
                pixels[px, py] = box.color

    img.save(output_path)
    print(f"Baked triplanar texture: {output_path} ({texture_size}x{texture_size})")
    return output_path


def convert_usda_to_usdc(usda_path: str, usdc_path: str = None) -> str:
    """
    Convert USDA to USDC (binary format).
    Requires usd-core package for true binary conversion.
    Falls back to keeping USDA if not available.
    """
    if usdc_path is None:
        usdc_path = usda_path.rsplit('.', 1)[0] + '.usdc'

    try:
        from pxr import Usd

        # Load and re-save as binary
        stage = Usd.Stage.Open(usda_path)
        stage.Export(usdc_path)
        print(f"Converted to USDC: {usdc_path}")
        return usdc_path

    except ImportError:
        print("Note: usd-core not installed. To get true binary USDC:")
        print("  pip install usd-core")
        print(f"Keeping USDA format: {usda_path}")
        return usda_path


def export_usd_spatial_atlas(
    spatial_result,  # SpatialMeshResult from spatial_merge
    output_path: str,
    up_axis: str = "Z",
    meters_per_unit: float = 0.01
) -> Dict[str, str]:
    """
    Export spatial-merged mesh to USD with packed texture atlas.

    This is the optimal mode:
    - Geometry: merged boxes (ignoring color) -> 60%+ reduction
    - Texture: packed atlas with per-voxel colors -> 100% visual fidelity
    - Hidden faces: culled -> additional 40-50% reduction

    Args:
        spatial_result: SpatialMeshResult from spatial_merge()
        output_path: Output .usd file path
        up_axis: Scene up axis
        meters_per_unit: Scene scale

    Returns:
        Dict with paths to generated files
    """
    from spatial_merge import SpatialMeshResult, PackedFace

    base, ext = os.path.splitext(output_path)
    if ext.lower() not in ('.usd', '.usda', '.usdc'):
        output_path = base + '.usd'

    output_dir = os.path.dirname(output_path) or '.'
    os.makedirs(output_dir, exist_ok=True)

    # Save atlas texture
    output_basename = os.path.splitext(os.path.basename(output_path))[0]
    texture_name = f"{output_basename}_atlas.png"
    texture_path = os.path.join(output_dir, texture_name)

    atlas_img = Image.fromarray(spatial_result.atlas_image)
    atlas_img.save(texture_path)
    print(f"Saved atlas: {texture_path} ({spatial_result.atlas_size}x{spatial_result.atlas_size})")

    # Generate USD content
    usd_content = generate_usd_header(up_axis, meters_per_unit)
    usd_content += generate_textured_material(texture_name)
    usd_content += generate_spatial_geometry(spatial_result)
    usd_content += "\n}\n"

    with open(output_path, 'w') as f:
        f.write(usd_content)

    print(f"Exported USD (Spatial Atlas): {output_path}")
    print(f"  Original voxels: {spatial_result.original_voxel_count:,}")
    print(f"  Merged boxes: {spatial_result.merged_box_count:,} ({spatial_result.reduction_ratio*100:.1f}% reduction)")
    print(f"  Visible faces: {spatial_result.visible_face_count:,}")

    return {
        'usd': output_path,
        'texture': texture_path
    }


def generate_spatial_geometry(spatial_result) -> str:
    """
    Generate geometry from spatial merge result with packed UV atlas.
    """
    atlas_size = spatial_result.atlas_size

    all_points = []
    all_normals = []
    all_uvs = []
    all_face_counts = []
    all_face_indices = []

    # Normal vectors for each face direction
    normal_map = {
        '+x': (1, 0, 0), '-x': (-1, 0, 0),
        '+y': (0, 1, 0), '-y': (0, -1, 0),
        '+z': (0, 0, 1), '-z': (0, 0, -1),
    }

    for face in spatial_result.faces:
        vertices = face.vertices  # (4, 3) array
        normal = normal_map[face.face_dir]

        # UV coordinates in 0-1 range
        # Face occupies [atlas_x, atlas_y] to [atlas_x+atlas_w, atlas_y+atlas_h] in pixels
        u0 = face.atlas_x / atlas_size
        v0 = face.atlas_y / atlas_size
        u1 = (face.atlas_x + face.atlas_w) / atlas_size
        v1 = (face.atlas_y + face.atlas_h) / atlas_size

        # UV corners (match vertex order)
        # Vertices are counter-clockwise from outside
        uvs = [
            (u0, v0),  # bottom-left
            (u0, v1),  # top-left
            (u1, v1),  # top-right
            (u1, v0),  # bottom-right
        ]

        face_base = len(all_points)

        for i in range(4):
            all_points.append(tuple(vertices[i]))
            all_normals.append(normal)
            all_uvs.append(uvs[i])

        all_face_counts.append(4)
        all_face_indices.extend([face_base, face_base + 1, face_base + 2, face_base + 3])

    # Format for USD
    points_str = ",\n                ".join([f"({p[0]:.4f}, {p[1]:.4f}, {p[2]:.4f})" for p in all_points])
    normals_str = ",\n                ".join([f"({n[0]:.4f}, {n[1]:.4f}, {n[2]:.4f})" for n in all_normals])
    uvs_str = ",\n                ".join([f"({uv[0]:.6f}, {uv[1]:.6f})" for uv in all_uvs])
    face_counts_str = ", ".join(map(str, all_face_counts))
    face_indices_str = ", ".join(map(str, all_face_indices))

    # Calculate extent
    if all_points:
        pts = np.array(all_points)
        min_pt, max_pt = pts.min(axis=0), pts.max(axis=0)
        extent_str = f"[({min_pt[0]:.4f}, {min_pt[1]:.4f}, {min_pt[2]:.4f}), ({max_pt[0]:.4f}, {max_pt[1]:.4f}, {max_pt[2]:.4f})]"
    else:
        extent_str = "[(0, 0, 0), (0, 0, 0)]"

    return f'''
    def Mesh "VoxelMesh" (
        prepend apiSchemas = ["MaterialBindingAPI"]
    )
    {{
        rel material:binding = </VoxelScene/Materials/VoxelMaterial>
        float3[] extent = {extent_str}
        int[] faceVertexCounts = [{face_counts_str}]
        int[] faceVertexIndices = [{face_indices_str}]
        point3f[] points = [
            {points_str}
        ]
        normal3f[] normals = [
            {normals_str}
        ]
        texCoord2f[] primvars:st = [
            {uvs_str}
        ] (
            interpolation = "vertex"
        )
        uniform token subdivisionScheme = "none"
    }}
'''


if __name__ == "__main__":
    from greedy_mesh import greedy_mesh
    import sys

    # Test
    test_voxels = {}
    for x in range(5):
        for y in range(5):
            for z in range(5):
                test_voxels[(x, y, z)] = (255, 100, 50)

    for x in range(3):
        for y in range(3):
            test_voxels[(x + 10, y, 0)] = (50, 100, 255)

    result = greedy_mesh(test_voxels, resolution=0.1)

    export_usd_with_texture(result, "test_output/test.usda")
