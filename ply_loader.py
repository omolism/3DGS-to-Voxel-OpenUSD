"""
PLY/3DGS Point Cloud Loader
Supports standard PLY and 3D Gaussian Splatting formats
"""

import numpy as np
from dataclasses import dataclass
from typing import Optional


@dataclass
class PointCloud:
    """Point cloud data structure"""
    positions: np.ndarray  # (N, 3) xyz coordinates
    colors: Optional[np.ndarray] = None  # (N, 3) RGB colors [0-255]
    normals: Optional[np.ndarray] = None  # (N, 3) normal vectors
    # 3DGS specific
    scales: Optional[np.ndarray] = None  # (N, 3) scale parameters
    rotations: Optional[np.ndarray] = None  # (N, 4) quaternion rotations
    opacities: Optional[np.ndarray] = None  # (N,) opacity values
    sh_coeffs: Optional[np.ndarray] = None  # (N, C) spherical harmonics


def load_ply(filepath: str) -> PointCloud:
    """Load PLY file (standard or 3DGS format)"""
    with open(filepath, 'rb') as f:
        header_lines = []
        while True:
            line = f.readline().decode('utf-8').strip()
            header_lines.append(line)
            if line == 'end_header':
                break

        header = parse_ply_header(header_lines)

        if header['format'] == 'binary_little_endian':
            data = read_binary_ply(f, header)
        else:
            data = read_ascii_ply(f, header)

    return data


def parse_ply_header(lines: list) -> dict:
    """Parse PLY header - properly handles multiple elements"""
    header = {
        'format': 'ascii',
        'vertex_count': 0,
        'properties': [],
        'elements': []  # List of all elements with their properties
    }

    current_element = None

    for line in lines:
        parts = line.split()
        if not parts:
            continue

        if parts[0] == 'format':
            header['format'] = parts[1]
        elif parts[0] == 'element':
            # Start a new element
            current_element = {
                'name': parts[1],
                'count': int(parts[2]),
                'properties': []
            }
            header['elements'].append(current_element)

            # Track vertex element specially
            if parts[1] == 'vertex':
                header['vertex_count'] = int(parts[2])
        elif parts[0] == 'property' and current_element is not None:
            dtype = parts[1]
            name = parts[2]
            current_element['properties'].append((name, dtype))

            # Only add vertex properties to main properties list
            if current_element['name'] == 'vertex':
                header['properties'].append((name, dtype))

    return header


def get_numpy_dtype(ply_type: str) -> np.dtype:
    """Convert PLY type to numpy dtype"""
    type_map = {
        'float': np.float32, 'float32': np.float32,
        'double': np.float64, 'float64': np.float64,
        'uchar': np.uint8, 'uint8': np.uint8,
        'int': np.int32, 'int32': np.int32,
        'short': np.int16, 'int16': np.int16,
    }
    return type_map.get(ply_type, np.float32)


def read_binary_ply(f, header: dict) -> PointCloud:
    """Read binary PLY data - only reads vertex element"""
    n_vertices = header['vertex_count']
    properties = header['properties']  # Only vertex properties

    dtype_list = [(name, get_numpy_dtype(dtype)) for name, dtype in properties]
    vertex_dtype = np.dtype(dtype_list)

    # Read exactly the vertex data (ignore other elements like extrinsic, intrinsic, etc.)
    vertex_data_size = n_vertices * vertex_dtype.itemsize
    vertex_bytes = f.read(vertex_data_size)

    if len(vertex_bytes) != vertex_data_size:
        raise ValueError(f"Expected {vertex_data_size} bytes for vertices, got {len(vertex_bytes)}")

    vertices = np.frombuffer(vertex_bytes, dtype=vertex_dtype)

    return extract_point_cloud_data(vertices, properties)


def read_ascii_ply(f, header: dict) -> PointCloud:
    """Read ASCII PLY data"""
    n_vertices = header['vertex_count']
    properties = header['properties']

    data = {name: [] for name, _ in properties}

    for _ in range(n_vertices):
        line = f.readline().decode('utf-8').strip()
        values = line.split()
        for i, (name, dtype) in enumerate(properties):
            if 'float' in dtype or 'double' in dtype:
                data[name].append(float(values[i]))
            else:
                data[name].append(int(values[i]))

    dtype_list = [(name, get_numpy_dtype(dtype)) for name, dtype in properties]
    vertices = np.zeros(n_vertices, dtype=np.dtype(dtype_list))
    for name, _ in properties:
        vertices[name] = np.array(data[name])

    return extract_point_cloud_data(vertices, properties)


def extract_point_cloud_data(vertices: np.ndarray, properties: list) -> PointCloud:
    """Extract PointCloud from structured array"""
    prop_names = [p[0] for p in properties]

    positions = np.column_stack([vertices['x'], vertices['y'], vertices['z']])

    colors = None
    if 'red' in prop_names:
        colors = np.column_stack([
            vertices['red'], vertices['green'], vertices['blue']
        ]).astype(np.uint8)

    normals = None
    if 'nx' in prop_names:
        normals = np.column_stack([vertices['nx'], vertices['ny'], vertices['nz']])

    scales = None
    if 'scale_0' in prop_names:
        scales = np.column_stack([
            vertices['scale_0'], vertices['scale_1'], vertices['scale_2']
        ])

    rotations = None
    if 'rot_0' in prop_names:
        rotations = np.column_stack([
            vertices['rot_0'], vertices['rot_1'], vertices['rot_2'], vertices['rot_3']
        ])

    opacities = None
    if 'opacity' in prop_names:
        opacities = vertices['opacity']

    sh_coeffs = None
    sh_props = [p for p in prop_names if p.startswith('f_dc') or p.startswith('f_rest')]
    if sh_props:
        sh_data = [vertices[p] for p in sorted(sh_props)]
        sh_coeffs = np.column_stack(sh_data) if sh_data else None

    return PointCloud(
        positions=positions,
        colors=colors,
        normals=normals,
        scales=scales,
        rotations=rotations,
        opacities=opacities,
        sh_coeffs=sh_coeffs
    )


def estimate_colors_from_sh(sh_coeffs: np.ndarray) -> np.ndarray:
    """Estimate RGB colors from spherical harmonics DC component"""
    if sh_coeffs is None or sh_coeffs.shape[1] < 3:
        return None

    SH_C0 = 0.28209479177387814
    dc = sh_coeffs[:, :3]
    colors = (0.5 + SH_C0 * dc) * 255
    colors = np.clip(colors, 0, 255).astype(np.uint8)

    return colors


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        pc = load_ply(sys.argv[1])
        print(f"Loaded {len(pc.positions)} points")
        print(f"Has colors: {pc.colors is not None}")
        print(f"Is 3DGS: {pc.scales is not None}")
