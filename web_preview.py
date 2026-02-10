"""
3DGS/PLY Voxel Preview - Web Interface
======================================
Real-time voxel preview with adjustable resolution using Gradio.
Now with multiple view modes: Point Cloud, Spatial Merge, and Greedy Mesh.

Run: python web_preview.py
Opens: http://localhost:7861

Cross-platform compatible (Windows/Linux/macOS)
"""

import os
import sys
import gradio as gr
import numpy as np
import plotly.graph_objects as go
from pathlib import Path
from scipy.spatial.transform import Rotation

from ply_loader import load_ply
from voxelizer import voxelize
from greedy_mesh import greedy_mesh
from spatial_merge import spatial_merge


def create_voxel_plot(voxels, resolution, origin, max_display=3000, rot_x=0, rot_y=0, rot_z=0):
    """Create 3D plotly figure with individual voxels (no merging, one cube per voxel)."""
    if not voxels:
        fig = go.Figure()
        fig.update_layout(height=700, title="No voxels to display")
        return fig

    voxel_list = list(voxels.items())

    # Sample if too many voxels
    if len(voxel_list) > max_display:
        indices = np.random.choice(len(voxel_list), max_display, replace=False)
        voxel_list = [voxel_list[i] for i in indices]

    # Collect all box mesh data
    all_vertices = []
    all_i = []
    all_j = []
    all_k = []
    all_colors = []
    vertex_offset = 0

    for pos, color in voxel_list:
        # Calculate voxel center in world coordinates
        center = origin + (np.array(pos) + 0.5) * resolution
        size_world = np.array([resolution, resolution, resolution]) * 0.95  # Slight gap

        vertices, faces, _ = create_box_mesh(center, size_world, color)
        all_vertices.append(vertices)

        for face in faces:
            all_i.append(face[0] + vertex_offset)
            all_j.append(face[1] + vertex_offset)
            all_k.append(face[2] + vertex_offset)
            all_colors.append(f'rgb({color[0]},{color[1]},{color[2]})')

        vertex_offset += 8

    # Combine all vertices
    all_vertices = np.vstack(all_vertices)

    # Apply global rotation
    if rot_x != 0 or rot_y != 0 or rot_z != 0:
        center = np.mean(all_vertices, axis=0)
        vertices_centered = all_vertices - center
        r = Rotation.from_euler('xyz', [rot_x, rot_y, rot_z], degrees=True)
        all_vertices = r.apply(vertices_centered) + center

    # Create mesh
    fig = go.Figure(data=[go.Mesh3d(
        x=all_vertices[:, 0],
        y=all_vertices[:, 1],
        z=all_vertices[:, 2],
        i=all_i,
        j=all_j,
        k=all_k,
        facecolor=all_colors,
        flatshading=True,
        lighting=dict(
            ambient=0.5,
            diffuse=0.8,
            specular=0.2,
            roughness=0.5
        ),
        lightposition=dict(x=100, y=200, z=300)
    )])

    fig.update_layout(
        height=700,
        scene=dict(
            aspectmode='data',
            xaxis=dict(title='X', showgrid=True, gridcolor='lightgray'),
            yaxis=dict(title='Y', showgrid=True, gridcolor='lightgray'),
            zaxis=dict(title='Z', showgrid=True, gridcolor='lightgray'),
            camera=dict(eye=dict(x=1.5, y=1.5, z=1.5))
        ),
        margin=dict(l=0, r=0, t=40, b=0),
        title=f"Voxels (No Merge): {len(voxel_list):,} voxels"
    )

    return fig

# Global cache for loaded point cloud
_pc_cache = {}


def load_point_cloud(file_path):
    """Load and cache point cloud."""
    if file_path is None:
        return None, "No file selected"

    path = file_path if isinstance(file_path, str) else file_path.name

    if path not in _pc_cache:
        try:
            _pc_cache[path] = load_ply(path)
        except Exception as e:
            return None, f"Error loading: {e}"

    pc = _pc_cache[path]
    return pc, f"Loaded {len(pc.positions):,} points"


def create_box_mesh(center, size_xyz, color):
    """Create vertices and faces for a box with arbitrary size.

    Args:
        center: (x, y, z) center position
        size_xyz: (sx, sy, sz) size in each dimension
        color: RGB tuple
    """
    x, y, z = center
    sx, sy, sz = size_xyz
    hx, hy, hz = sx / 2, sy / 2, sz / 2

    # 8 vertices of box
    vertices = np.array([
        [x-hx, y-hy, z-hz], [x+hx, y-hy, z-hz], [x+hx, y+hy, z-hz], [x-hx, y+hy, z-hz],
        [x-hx, y-hy, z+hz], [x+hx, y-hy, z+hz], [x+hx, y+hy, z+hz], [x-hx, y+hy, z+hz]
    ])

    # 12 triangles (2 per face)
    faces = np.array([
        [0,1,2], [0,2,3],  # bottom
        [4,6,5], [4,7,6],  # top
        [0,4,5], [0,5,1],  # front
        [2,6,7], [2,7,3],  # back
        [0,3,7], [0,7,4],  # left
        [1,5,6], [1,6,2],  # right
    ])

    return vertices, faces, color


def create_spatial_mesh_plot(spatial_result, max_display=3000, rot_x=0, rot_y=0, rot_z=0):
    """Create 3D plotly figure with spatial-merged boxes (multi-color per box)."""
    if not spatial_result.boxes:
        fig = go.Figure()
        fig.update_layout(height=700, title="No voxels to display")
        return fig

    boxes = spatial_result.boxes
    resolution = spatial_result.resolution
    origin = spatial_result.origin

    # Sample if too many boxes
    if len(boxes) > max_display:
        indices = np.random.choice(len(boxes), max_display, replace=False)
        boxes = [boxes[i] for i in indices]

    # Collect all box mesh data
    all_vertices = []
    all_i = []
    all_j = []
    all_k = []
    all_colors = []
    vertex_offset = 0

    for box in boxes:
        # Calculate box center and size in world coordinates
        min_pos = np.array(box.min_pos)
        max_pos = np.array(box.max_pos)
        size_grid = max_pos - min_pos + 1  # Size in grid units

        # World position: center of the merged box
        center = origin + (min_pos + size_grid / 2) * resolution
        size_world = size_grid * resolution * 0.98  # Slight gap for visibility

        # Get average color for the box (for display purposes)
        if box.voxel_colors:
            colors = list(box.voxel_colors.values())
            avg_color = tuple(int(np.mean([c[i] for c in colors])) for i in range(3))
        else:
            avg_color = (128, 128, 128)

        vertices, faces, _ = create_box_mesh(center, size_world, avg_color)
        all_vertices.append(vertices)

        for face in faces:
            all_i.append(face[0] + vertex_offset)
            all_j.append(face[1] + vertex_offset)
            all_k.append(face[2] + vertex_offset)
            all_colors.append(f'rgb({avg_color[0]},{avg_color[1]},{avg_color[2]})')

        vertex_offset += 8

    # Combine all vertices
    all_vertices = np.vstack(all_vertices)

    # Apply global rotation to all vertices
    if rot_x != 0 or rot_y != 0 or rot_z != 0:
        center = np.mean(all_vertices, axis=0)
        vertices_centered = all_vertices - center
        r = Rotation.from_euler('xyz', [rot_x, rot_y, rot_z], degrees=True)
        all_vertices = r.apply(vertices_centered) + center

    # Create mesh
    fig = go.Figure(data=[go.Mesh3d(
        x=all_vertices[:, 0],
        y=all_vertices[:, 1],
        z=all_vertices[:, 2],
        i=all_i,
        j=all_j,
        k=all_k,
        facecolor=all_colors,
        flatshading=True,
        lighting=dict(
            ambient=0.5,
            diffuse=0.8,
            specular=0.2,
            roughness=0.5
        ),
        lightposition=dict(x=100, y=200, z=300)
    )])

    reduction = spatial_result.reduction_ratio * 100
    fig.update_layout(
        height=700,
        scene=dict(
            aspectmode='data',
            xaxis=dict(title='X', showgrid=True, gridcolor='lightgray'),
            yaxis=dict(title='Y', showgrid=True, gridcolor='lightgray'),
            zaxis=dict(title='Z', showgrid=True, gridcolor='lightgray'),
            camera=dict(
                eye=dict(x=1.5, y=1.5, z=1.5)
            )
        ),
        margin=dict(l=0, r=0, t=40, b=0),
        title=f"Spatial Merge: {spatial_result.original_voxel_count:,} voxels → {len(boxes):,} boxes ({reduction:.1f}% reduction)"
    )

    return fig


def create_greedy_mesh_plot(mesh_result, max_display=3000, rot_x=0, rot_y=0, rot_z=0):
    """Create 3D plotly figure with greedy-meshed boxes (merged voxels)."""
    if not mesh_result.boxes:
        fig = go.Figure()
        fig.update_layout(height=700, title="No voxels to display")
        return fig

    boxes = mesh_result.boxes
    resolution = mesh_result.resolution
    origin = mesh_result.origin

    # Sample if too many boxes
    if len(boxes) > max_display:
        indices = np.random.choice(len(boxes), max_display, replace=False)
        boxes = [boxes[i] for i in indices]

    # Collect all box mesh data
    all_vertices = []
    all_i = []
    all_j = []
    all_k = []
    all_colors = []
    vertex_offset = 0

    for box in boxes:
        # Calculate box center and size in world coordinates
        min_pos = np.array(box.min_pos)
        max_pos = np.array(box.max_pos)
        size_grid = max_pos - min_pos + 1  # Size in grid units

        # World position: center of the merged box
        center = origin + (min_pos + size_grid / 2) * resolution
        size_world = size_grid * resolution * 0.98  # Slight gap for visibility

        vertices, faces, _ = create_box_mesh(center, size_world, box.color)
        all_vertices.append(vertices)

        for face in faces:
            all_i.append(face[0] + vertex_offset)
            all_j.append(face[1] + vertex_offset)
            all_k.append(face[2] + vertex_offset)
            all_colors.append(f'rgb({box.color[0]},{box.color[1]},{box.color[2]})')

        vertex_offset += 8

    # Combine all vertices
    all_vertices = np.vstack(all_vertices)

    # Apply global rotation to all vertices
    if rot_x != 0 or rot_y != 0 or rot_z != 0:
        center = np.mean(all_vertices, axis=0)
        vertices_centered = all_vertices - center
        r = Rotation.from_euler('xyz', [rot_x, rot_y, rot_z], degrees=True)
        all_vertices = r.apply(vertices_centered) + center

    # Create mesh
    fig = go.Figure(data=[go.Mesh3d(
        x=all_vertices[:, 0],
        y=all_vertices[:, 1],
        z=all_vertices[:, 2],
        i=all_i,
        j=all_j,
        k=all_k,
        facecolor=all_colors,
        flatshading=True,
        lighting=dict(
            ambient=0.5,
            diffuse=0.8,
            specular=0.2,
            roughness=0.5
        ),
        lightposition=dict(x=100, y=200, z=300)
    )])

    reduction = mesh_result.reduction_ratio * 100
    fig.update_layout(
        height=700,
        scene=dict(
            aspectmode='data',
            xaxis=dict(title='X', showgrid=True, gridcolor='lightgray'),
            yaxis=dict(title='Y', showgrid=True, gridcolor='lightgray'),
            zaxis=dict(title='Z', showgrid=True, gridcolor='lightgray'),
            camera=dict(
                eye=dict(x=1.5, y=1.5, z=1.5)
            )
        ),
        margin=dict(l=0, r=0, t=40, b=0),
        title=f"Greedy Mesh: {mesh_result.original_voxel_count:,} voxels → {len(boxes):,} boxes ({reduction:.1f}% reduction)"
    )

    return fig


def preview_voxels(file, resolution, color_levels, minecraft_mode, view_mode, merge_mode, color_tolerance, rot_x, rot_y, rot_z):
    """Main preview function - called when parameters change."""
    if file is None:
        empty_fig = go.Figure()
        empty_fig.update_layout(height=700, title="Please load a PLY file")
        return empty_fig, "No file loaded"

    # Load point cloud
    pc, load_msg = load_point_cloud(file.name if hasattr(file, 'name') else file)
    if pc is None:
        empty_fig = go.Figure()
        empty_fig.update_layout(height=700, title=load_msg)
        return empty_fig, load_msg

    # Voxelize for all voxel modes
    try:
        grid = voxelize(
            pc,
            resolution=resolution,
            color_levels=int(color_levels) if color_levels > 0 else 0,
            minecraft_mode=minecraft_mode
        )
    except Exception as e:
        empty_fig = go.Figure()
        empty_fig.update_layout(height=700, title=f"Voxelization error: {e}")
        return empty_fig, f"Error: {e}"

    # Voxel mode (no merge) - show individual colored cubes
    if view_mode == "voxel":
        fig = create_voxel_plot(
            grid.voxels,
            grid.resolution,
            grid.origin,
            rot_x=rot_x, rot_y=rot_y, rot_z=rot_z
        )
        stats = f"""Points: {len(pc.positions):,}
Voxels: {len(grid.voxels):,}
Resolution: {resolution}
View mode: VOXEL (no merge, original colors)
Color levels: {int(color_levels) if color_levels > 0 else 'Original'}
Rotation: X={rot_x}, Y={rot_y}, Z={rot_z}"""
        return fig, stats

    # Use spatial merge (best quality) or greedy mesh (color-based)
    elif view_mode == "spatial":
        try:
            spatial_result = spatial_merge(
                grid.voxels,
                resolution=grid.resolution,
                origin=grid.origin,
                atlas_size=2048,
                pixels_per_voxel=2
            )
        except Exception as e:
            empty_fig = go.Figure()
            empty_fig.update_layout(height=700, title=f"Spatial merge error: {e}")
            return empty_fig, f"Error: {e}"

        # Create plot with spatial merged boxes
        fig = create_spatial_mesh_plot(
            spatial_result,
            rot_x=rot_x, rot_y=rot_y, rot_z=rot_z
        )

        # Stats for spatial mode
        reduction = spatial_result.reduction_ratio * 100
        large_boxes = sum(1 for b in spatial_result.boxes if b.volume > 1)
        stats = f"""Points: {len(pc.positions):,}
Voxels: {len(grid.voxels):,}
Merged boxes: {spatial_result.merged_box_count:,} ({reduction:.1f}% reduction)
Large boxes (>1 voxel): {large_boxes} ({large_boxes/max(1,spatial_result.merged_box_count)*100:.1f}%)
Visible faces: {spatial_result.visible_face_count:,}
Resolution: {resolution}
View mode: SPATIAL (best quality)
Color levels: {int(color_levels) if color_levels > 0 else 'Original'}
Rotation: X={rot_x}, Y={rot_y}, Z={rot_z}"""

    else:  # greedy mode
        # Apply greedy meshing with selected merge mode
        try:
            mesh_result = greedy_mesh(
                grid.voxels,
                grid.resolution,
                grid.origin,
                color_tolerance=color_tolerance,
                merge_mode=merge_mode
            )
        except Exception as e:
            empty_fig = go.Figure()
            empty_fig.update_layout(height=700, title=f"Greedy mesh error: {e}")
            return empty_fig, f"Error: {e}"

        # Create plot with merged boxes
        fig = create_greedy_mesh_plot(
            mesh_result,
            rot_x=rot_x, rot_y=rot_y, rot_z=rot_z
        )

        # Stats
        reduction = mesh_result.reduction_ratio * 100
        large_boxes = sum(1 for b in mesh_result.boxes if b.volume > 1)
        stats = f"""Points: {len(pc.positions):,}
Voxels: {len(grid.voxels):,}
Merged boxes: {mesh_result.merged_box_count:,} ({reduction:.1f}% reduction)
Large boxes (>1 voxel): {large_boxes} ({large_boxes/max(1,mesh_result.merged_box_count)*100:.1f}%)
Unique colors: {len(mesh_result.unique_colors)}
Resolution: {resolution}
View mode: Greedy ({merge_mode}, tolerance={color_tolerance})
Color levels: {int(color_levels) if color_levels > 0 else 'Original'}
Rotation: X={rot_x}, Y={rot_y}, Z={rot_z}"""

    return fig, stats


def export_usd(file, resolution, color_levels, minecraft_mode, view_mode, merge_mode, color_tolerance, output_name, output_format, output_dir):
    """Export to USD file with vertex colors (no texture)."""
    try:
        if file is None:
            return "No file loaded"

        from simple_exporter import export_usd_voxels_simple, export_usd_spatial_simple, export_usd_greedy_simple
        from usd_exporter import convert_usda_to_usdc

        # Load
        pc, msg = load_point_cloud(file.name if hasattr(file, 'name') else file)
        if pc is None:
            return msg

        # Voxelize
        grid = voxelize(
            pc,
            resolution=resolution,
            color_levels=int(color_levels) if color_levels > 0 else 0,
            minecraft_mode=minecraft_mode
        )

        # Determine output directory
        if output_dir and output_dir.strip():
            out_dir = Path(output_dir.strip())
            out_dir.mkdir(parents=True, exist_ok=True)
        else:
            out_dir = Path(file.name).parent

        output_path = out_dir / f"{output_name}.usda"

        if view_mode == "voxel":
            # Export individual voxels (no merge)
            final_usd = export_usd_voxels_simple(grid.voxels, grid.resolution, grid.origin, str(output_path))
            if output_format in [".usd", ".usdc"]:
                final_usd = convert_usda_to_usdc(final_usd)
                Path(output_path).unlink(missing_ok=True)
            return f"Exported (Voxel Mode):\n  USD: {final_usd}\n  Voxels: {len(grid.voxels):,}"

        elif view_mode == "spatial":
            # Use spatial merge
            spatial_result = spatial_merge(grid.voxels, resolution=grid.resolution, origin=grid.origin, atlas_size=2048, pixels_per_voxel=2)
            final_usd = export_usd_spatial_simple(spatial_result, str(output_path))
            if output_format in [".usd", ".usdc"]:
                final_usd = convert_usda_to_usdc(final_usd)
                Path(output_path).unlink(missing_ok=True)
            return f"Exported (Spatial Mode):\n  USD: {final_usd}\n  Boxes: {spatial_result.merged_box_count:,}\n  Faces: {spatial_result.visible_face_count:,}"

        else:  # greedy mode
            mesh_result = greedy_mesh(grid.voxels, grid.resolution, grid.origin, color_tolerance=color_tolerance, merge_mode=merge_mode)
            final_usd = export_usd_greedy_simple(mesh_result, str(output_path))
            if output_format in [".usd", ".usdc"]:
                final_usd = convert_usda_to_usdc(final_usd)
                Path(output_path).unlink(missing_ok=True)
            return f"Exported (Greedy Mode):\n  USD: {final_usd}\n  Boxes: {mesh_result.merged_box_count:,}"

    except Exception as e:
        import traceback
        return f"Export Error: {str(e)}"


# Build Gradio interface
with gr.Blocks(title="3DGS Voxel Preview") as app:
    gr.Markdown("# 3DGS/PLY Voxel Preview")
    gr.Markdown("Load a PLY file and adjust parameters to see real-time voxel preview")

    with gr.Row():
        with gr.Column(scale=1):
            file_input = gr.File(
                label="PLY File",
                file_types=[".ply"],
                type="filepath"
            )

            resolution_slider = gr.Slider(
                minimum=0.02,
                maximum=0.5,
                value=0.1,
                step=0.01,
                label="Voxel Resolution (smaller = more detail)"
            )

            color_levels = gr.Radio(
                choices=[("8 (stylized)", 8), ("16 (balanced)", 16), ("32 (detailed)", 32), ("Original", 0)],
                value=0,
                label="Color Quantization"
            )

            minecraft_mode = gr.Checkbox(
                label="Minecraft-style color continuity",
                value=False
            )

            gr.Markdown("### View Mode")
            view_mode = gr.Radio(
                choices=[
                    ("Voxel (No Merge)", "voxel"),
                    ("Spatial (Best)", "spatial"),
                    ("Greedy (Color)", "greedy")
                ],
                value="spatial",
                label="Display Mode"
            )

            gr.Markdown("### Greedy Merge Settings (for Greedy mode)")
            merge_mode = gr.Radio(
                choices=[
                    ("Exact color", "exact"),
                    ("Region grow", "region"),
                    ("Aggressive", "aggressive")
                ],
                value="region",
                label="Greedy Merge Mode (only for Greedy mode)"
            )

            color_tolerance = gr.Slider(
                minimum=0,
                maximum=100,
                value=30,
                step=5,
                label="Color Tolerance (for region/aggressive)"
            )

            gr.Markdown("### Rotation Controls")
            with gr.Row():
                rot_x = gr.Slider(
                    minimum=-180, maximum=180, value=0, step=5,
                    label="Rotate X"
                )
            with gr.Row():
                rot_y = gr.Slider(
                    minimum=-180, maximum=180, value=0, step=5,
                    label="Rotate Y"
                )
            with gr.Row():
                rot_z = gr.Slider(
                    minimum=-180, maximum=180, value=0, step=5,
                    label="Rotate Z"
                )

            stats_text = gr.Textbox(
                label="Statistics",
                lines=8,
                interactive=False
            )

        with gr.Column(scale=2):
            plot_output = gr.Plot(label="Voxel Preview")

            # Export controls - below the preview for visibility
            gr.Markdown("### Export USD")
            with gr.Row():
                output_name = gr.Textbox(
                    label="Output name",
                    value="output_voxel",
                    scale=2
                )
                output_format = gr.Dropdown(
                    choices=[".usda", ".usd", ".usdc"],
                    value=".usd",
                    label="Format",
                    scale=1
                )
                export_btn = gr.Button("Export", scale=1, variant="primary")

            output_dir = gr.Textbox(
                label="Output directory (leave empty = same as input PLY)",
                value="",
                placeholder="e.g. C:/output or /home/user/output"
            )

            export_result = gr.Textbox(
                label="Export Result",
                lines=2,
                interactive=False
            )

    # Event handlers
    inputs = [file_input, resolution_slider, color_levels, minecraft_mode, view_mode, merge_mode, color_tolerance, rot_x, rot_y, rot_z]
    outputs = [plot_output, stats_text]

    # Update on file change
    file_input.change(
        fn=preview_voxels,
        inputs=inputs,
        outputs=outputs
    )

    # Update on slider release
    resolution_slider.release(
        fn=preview_voxels,
        inputs=inputs,
        outputs=outputs
    )

    # Update on other parameter changes
    color_levels.change(fn=preview_voxels, inputs=inputs, outputs=outputs)
    minecraft_mode.change(fn=preview_voxels, inputs=inputs, outputs=outputs)
    view_mode.change(fn=preview_voxels, inputs=inputs, outputs=outputs)
    merge_mode.change(fn=preview_voxels, inputs=inputs, outputs=outputs)
    color_tolerance.release(fn=preview_voxels, inputs=inputs, outputs=outputs)

    # Rotation sliders
    rot_x.release(fn=preview_voxels, inputs=inputs, outputs=outputs)
    rot_y.release(fn=preview_voxels, inputs=inputs, outputs=outputs)
    rot_z.release(fn=preview_voxels, inputs=inputs, outputs=outputs)

    # Export button
    export_btn.click(
        fn=export_usd,
        inputs=[file_input, resolution_slider, color_levels, minecraft_mode, view_mode, merge_mode, color_tolerance, output_name, output_format, output_dir],
        outputs=export_result
    )


def get_default_port():
    """Get default port, checking if already in use."""
    import socket
    for port in [7861, 7862, 7863, 7864, 7865]:
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.bind(('127.0.0.1', port))
                return port
        except OSError:
            continue
    return 7861  # Fallback


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="3DGS/PLY Voxel Preview Web Interface")
    parser.add_argument("--port", "-p", type=int, default=None, help="Server port (default: auto-detect)")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Server host (default: 127.0.0.1)")
    parser.add_argument("--share", action="store_true", help="Create public Gradio link")
    parser.add_argument("--no-browser", action="store_true", help="Don't open browser automatically")
    args = parser.parse_args()

    port = args.port if args.port else get_default_port()

    print("=" * 50)
    print("3DGS/PLY Voxel Preview - Web Interface")
    print("=" * 50)
    print(f"Platform: {sys.platform}")
    print(f"Open http://{args.host}:{port} in your browser")
    print("=" * 50)

    app.launch(
        server_name=args.host,
        server_port=port,
        share=args.share,
        inbrowser=not args.no_browser
    )
