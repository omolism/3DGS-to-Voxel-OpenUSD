"""
Simple USD Exporter - Vertex Colors Only (No UV, No Texture)
============================================================
Export voxels directly with vertex colors, no texture dependencies.
"""

import numpy as np
from typing import Dict, Tuple
import os


def export_usd_voxels_simple(
    voxels: Dict[Tuple[int, int, int], Tuple[int, int, int]],
    resolution: float,
    origin: np.ndarray,
    output_path: str,
    up_axis: str = "Z",
    meters_per_unit: float = 0.01,
    cull_hidden: bool = True
) -> str:
    """Export voxels to USD with vertex colors (NO texture, NO UV)."""
    base, ext = os.path.splitext(output_path)
    if ext.lower() not in ('.usd', '.usda', '.usdc'):
        output_path = base + '.usda'
    os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)

    occupied = set(voxels.keys())
    directions = {'+x': (1,0,0), '-x': (-1,0,0), '+y': (0,1,0), '-y': (0,-1,0), '+z': (0,0,1), '-z': (0,0,-1)}
    face_defs = [
        {'verts': [0,2,3,1], 'normal': (0,0,-1), 'dir': '-z'},
        {'verts': [4,5,7,6], 'normal': (0,0,1), 'dir': '+z'},
        {'verts': [0,1,5,4], 'normal': (0,-1,0), 'dir': '-y'},
        {'verts': [2,6,7,3], 'normal': (0,1,0), 'dir': '+y'},
        {'verts': [0,4,6,2], 'normal': (-1,0,0), 'dir': '-x'},
        {'verts': [1,3,7,5], 'normal': (1,0,0), 'dir': '+x'},
    ]

    all_points, all_normals, all_colors = [], [], []
    all_face_counts, all_face_indices = [], []
    faces_culled, total_faces = 0, 0

    for pos, color in voxels.items():
        x, y, z = pos
        min_w = (origin[0] + x*resolution, origin[1] + y*resolution, origin[2] + z*resolution)
        max_w = (origin[0] + (x+1)*resolution, origin[1] + (y+1)*resolution, origin[2] + (z+1)*resolution)
        corners = [
            (min_w[0], min_w[1], min_w[2]), (max_w[0], min_w[1], min_w[2]),
            (min_w[0], max_w[1], min_w[2]), (max_w[0], max_w[1], min_w[2]),
            (min_w[0], min_w[1], max_w[2]), (max_w[0], min_w[1], max_w[2]),
            (min_w[0], max_w[1], max_w[2]), (max_w[0], max_w[1], max_w[2]),
        ]
        r, g, b = color[0]/255.0, color[1]/255.0, color[2]/255.0

        for face in face_defs:
            total_faces += 1
            if cull_hidden:
                dx, dy, dz = directions[face['dir']]
                if (x+dx, y+dy, z+dz) in occupied:
                    faces_culled += 1
                    continue
            face_base = len(all_points)
            for vi in face['verts']:
                all_points.append(corners[vi])
                all_normals.append(face['normal'])
                all_colors.append((r, g, b))
            all_face_counts.append(4)
            all_face_indices.extend([face_base, face_base+1, face_base+2, face_base+3])

    points_str = ", ".join([f"({p[0]:.4f}, {p[1]:.4f}, {p[2]:.4f})" for p in all_points])
    normals_str = ", ".join([f"({n[0]:.4f}, {n[1]:.4f}, {n[2]:.4f})" for n in all_normals])
    colors_str = ", ".join([f"({c[0]:.4f}, {c[1]:.4f}, {c[2]:.4f})" for c in all_colors])

    if all_points:
        pts = np.array(all_points)
        extent_str = f"[({pts[:,0].min():.4f}, {pts[:,1].min():.4f}, {pts[:,2].min():.4f}), ({pts[:,0].max():.4f}, {pts[:,1].max():.4f}, {pts[:,2].max():.4f})]"
    else:
        extent_str = "[(0, 0, 0), (0, 0, 0)]"

    usd_content = f'''#usda 1.0
(
    defaultPrim = "VoxelScene"
    metersPerUnit = {meters_per_unit}
    upAxis = "{up_axis}"
    doc = "Voxel Export - Vertex Colors (No Texture)"
)

def Xform "VoxelScene" (kind = "assembly")
{{
    def Scope "Materials"
    {{
        def Material "VoxelMaterial"
        {{
            token outputs:surface.connect = </VoxelScene/Materials/VoxelMaterial/PBRShader.outputs:surface>
            def Shader "PBRShader"
            {{
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor.connect = </VoxelScene/Materials/VoxelMaterial/ColorReader.outputs:result>
                float inputs:metallic = 0.0
                float inputs:roughness = 0.5
                token outputs:surface
            }}
            def Shader "ColorReader"
            {{
                uniform token info:id = "UsdPrimvarReader_float3"
                string inputs:varname = "displayColor"
                float3 outputs:result
            }}
        }}
    }}

    def Mesh "VoxelMesh" (prepend apiSchemas = ["MaterialBindingAPI"])
    {{
        rel material:binding = </VoxelScene/Materials/VoxelMaterial>
        float3[] extent = {extent_str}
        int[] faceVertexCounts = [{", ".join(map(str, all_face_counts))}]
        int[] faceVertexIndices = [{", ".join(map(str, all_face_indices))}]
        point3f[] points = [{points_str}]
        normal3f[] normals = [{normals_str}]
        color3f[] primvars:displayColor = [{colors_str}] (interpolation = "vertex")
        uniform token subdivisionScheme = "none"
    }}
}}
'''
    with open(output_path, 'w') as f:
        f.write(usd_content)
    print(f"Exported USD (Vertex Colors): {output_path}")
    print(f"  Voxels: {len(voxels):,}, Visible faces: {total_faces - faces_culled:,}")
    return output_path


def export_usd_spatial_simple(spatial_result, output_path: str, up_axis: str = "Z", meters_per_unit: float = 0.01) -> str:
    """Export spatial-merged mesh with vertex colors (NO texture)."""
    base, ext = os.path.splitext(output_path)
    if ext.lower() not in ('.usd', '.usda', '.usdc'):
        output_path = base + '.usda'
    os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)

    all_points, all_normals, all_colors = [], [], []
    all_face_counts, all_face_indices = [], []
    normal_map = {'+x': (1,0,0), '-x': (-1,0,0), '+y': (0,1,0), '-y': (0,-1,0), '+z': (0,0,1), '-z': (0,0,-1)}

    for face in spatial_result.faces:
        vertices = face.vertices
        normal = normal_map[face.face_dir]
        box = spatial_result.boxes[face.box_idx]
        if box.voxel_colors:
            colors_list = list(box.voxel_colors.values())
            avg_color = tuple(int(np.mean([c[i] for c in colors_list])) for i in range(3))
        else:
            avg_color = (128, 128, 128)
        r, g, b = avg_color[0]/255.0, avg_color[1]/255.0, avg_color[2]/255.0

        face_base = len(all_points)
        for i in range(4):
            all_points.append(tuple(vertices[i]))
            all_normals.append(normal)
            all_colors.append((r, g, b))
        all_face_counts.append(4)
        all_face_indices.extend([face_base, face_base+1, face_base+2, face_base+3])

    points_str = ", ".join([f"({p[0]:.4f}, {p[1]:.4f}, {p[2]:.4f})" for p in all_points])
    normals_str = ", ".join([f"({n[0]:.4f}, {n[1]:.4f}, {n[2]:.4f})" for n in all_normals])
    colors_str = ", ".join([f"({c[0]:.4f}, {c[1]:.4f}, {c[2]:.4f})" for c in all_colors])

    if all_points:
        pts = np.array(all_points)
        extent_str = f"[({pts[:,0].min():.4f}, {pts[:,1].min():.4f}, {pts[:,2].min():.4f}), ({pts[:,0].max():.4f}, {pts[:,1].max():.4f}, {pts[:,2].max():.4f})]"
    else:
        extent_str = "[(0, 0, 0), (0, 0, 0)]"

    usd_content = f'''#usda 1.0
(
    defaultPrim = "VoxelScene"
    metersPerUnit = {meters_per_unit}
    upAxis = "{up_axis}"
    doc = "Spatial Merged Voxels - Vertex Colors (No Texture)"
)

def Xform "VoxelScene" (kind = "assembly")
{{
    def Scope "Materials"
    {{
        def Material "VoxelMaterial"
        {{
            token outputs:surface.connect = </VoxelScene/Materials/VoxelMaterial/PBRShader.outputs:surface>
            def Shader "PBRShader"
            {{
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor.connect = </VoxelScene/Materials/VoxelMaterial/ColorReader.outputs:result>
                float inputs:metallic = 0.0
                float inputs:roughness = 0.5
                token outputs:surface
            }}
            def Shader "ColorReader"
            {{
                uniform token info:id = "UsdPrimvarReader_float3"
                string inputs:varname = "displayColor"
                float3 outputs:result
            }}
        }}
    }}

    def Mesh "VoxelMesh" (prepend apiSchemas = ["MaterialBindingAPI"])
    {{
        rel material:binding = </VoxelScene/Materials/VoxelMaterial>
        float3[] extent = {extent_str}
        int[] faceVertexCounts = [{", ".join(map(str, all_face_counts))}]
        int[] faceVertexIndices = [{", ".join(map(str, all_face_indices))}]
        point3f[] points = [{points_str}]
        normal3f[] normals = [{normals_str}]
        color3f[] primvars:displayColor = [{colors_str}] (interpolation = "vertex")
        uniform token subdivisionScheme = "none"
    }}
}}
'''
    with open(output_path, 'w') as f:
        f.write(usd_content)
    print(f"Exported USD (Spatial + Vertex Colors): {output_path}")
    print(f"  Merged boxes: {spatial_result.merged_box_count:,}, Visible faces: {spatial_result.visible_face_count:,}")
    return output_path


def export_usd_greedy_simple(mesh_result, output_path: str, up_axis: str = "Z", meters_per_unit: float = 0.01) -> str:
    """Export greedy-meshed boxes with vertex colors (NO texture)."""
    base, ext = os.path.splitext(output_path)
    if ext.lower() not in ('.usd', '.usda', '.usdc'):
        output_path = base + '.usda'
    os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)

    resolution, origin = mesh_result.resolution, mesh_result.origin
    all_points, all_normals, all_colors = [], [], []
    all_face_counts, all_face_indices = [], []

    face_defs = [
        {'verts': [0,2,3,1], 'normal': (0,0,-1)},
        {'verts': [4,5,7,6], 'normal': (0,0,1)},
        {'verts': [0,1,5,4], 'normal': (0,-1,0)},
        {'verts': [2,6,7,3], 'normal': (0,1,0)},
        {'verts': [0,4,6,2], 'normal': (-1,0,0)},
        {'verts': [1,3,7,5], 'normal': (1,0,0)},
    ]

    for box in mesh_result.boxes:
        min_w = (origin[0] + box.min_pos[0]*resolution, origin[1] + box.min_pos[1]*resolution, origin[2] + box.min_pos[2]*resolution)
        max_w = (origin[0] + (box.max_pos[0]+1)*resolution, origin[1] + (box.max_pos[1]+1)*resolution, origin[2] + (box.max_pos[2]+1)*resolution)
        corners = [
            (min_w[0], min_w[1], min_w[2]), (max_w[0], min_w[1], min_w[2]),
            (min_w[0], max_w[1], min_w[2]), (max_w[0], max_w[1], min_w[2]),
            (min_w[0], min_w[1], max_w[2]), (max_w[0], min_w[1], max_w[2]),
            (min_w[0], max_w[1], max_w[2]), (max_w[0], max_w[1], max_w[2]),
        ]
        r, g, b = box.color[0]/255.0, box.color[1]/255.0, box.color[2]/255.0

        for face in face_defs:
            face_base = len(all_points)
            for vi in face['verts']:
                all_points.append(corners[vi])
                all_normals.append(face['normal'])
                all_colors.append((r, g, b))
            all_face_counts.append(4)
            all_face_indices.extend([face_base, face_base+1, face_base+2, face_base+3])

    points_str = ", ".join([f"({p[0]:.4f}, {p[1]:.4f}, {p[2]:.4f})" for p in all_points])
    normals_str = ", ".join([f"({n[0]:.4f}, {n[1]:.4f}, {n[2]:.4f})" for n in all_normals])
    colors_str = ", ".join([f"({c[0]:.4f}, {c[1]:.4f}, {c[2]:.4f})" for c in all_colors])

    if all_points:
        pts = np.array(all_points)
        extent_str = f"[({pts[:,0].min():.4f}, {pts[:,1].min():.4f}, {pts[:,2].min():.4f}), ({pts[:,0].max():.4f}, {pts[:,1].max():.4f}, {pts[:,2].max():.4f})]"
    else:
        extent_str = "[(0, 0, 0), (0, 0, 0)]"

    usd_content = f'''#usda 1.0
(
    defaultPrim = "VoxelScene"
    metersPerUnit = {meters_per_unit}
    upAxis = "{up_axis}"
    doc = "Greedy Meshed Voxels - Vertex Colors (No Texture)"
)

def Xform "VoxelScene" (kind = "assembly")
{{
    def Scope "Materials"
    {{
        def Material "VoxelMaterial"
        {{
            token outputs:surface.connect = </VoxelScene/Materials/VoxelMaterial/PBRShader.outputs:surface>
            def Shader "PBRShader"
            {{
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor.connect = </VoxelScene/Materials/VoxelMaterial/ColorReader.outputs:result>
                float inputs:metallic = 0.0
                float inputs:roughness = 0.5
                token outputs:surface
            }}
            def Shader "ColorReader"
            {{
                uniform token info:id = "UsdPrimvarReader_float3"
                string inputs:varname = "displayColor"
                float3 outputs:result
            }}
        }}
    }}

    def Mesh "VoxelMesh" (prepend apiSchemas = ["MaterialBindingAPI"])
    {{
        rel material:binding = </VoxelScene/Materials/VoxelMaterial>
        float3[] extent = {extent_str}
        int[] faceVertexCounts = [{", ".join(map(str, all_face_counts))}]
        int[] faceVertexIndices = [{", ".join(map(str, all_face_indices))}]
        point3f[] points = [{points_str}]
        normal3f[] normals = [{normals_str}]
        color3f[] primvars:displayColor = [{colors_str}] (interpolation = "vertex")
        uniform token subdivisionScheme = "none"
    }}
}}
'''
    with open(output_path, 'w') as f:
        f.write(usd_content)
    print(f"Exported USD (Greedy + Vertex Colors): {output_path}")
    print(f"  Merged boxes: {mesh_result.merged_box_count:,}")
    return output_path
