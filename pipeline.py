"""
3DGS/PLY to Greedy-Meshed USD Pipeline
======================================
With UV-mapped color atlas for style transfer support

UV Modes:
- spatial (DEFAULT): Best quality - spatial merge + packed texture atlas
                     60%+ geometry reduction, 100% color fidelity
- atlas: Color-based UV (original) - each color maps to atlas coordinate
- triplanar: World-space UV - continuous textures based on position

Usage:
    python pipeline.py input.ply output.usda --resolution 0.1

Output:
    output.usda         - USD file with UV-mapped mesh
    color_atlas.png     - Color texture (replace for style transfer)
"""

import argparse
import os
import sys

from ply_loader import load_ply
from voxelizer import voxelize
from greedy_mesh import greedy_mesh, print_mesh_stats
from usd_exporter import export_usd_with_texture, export_usd_vertex_colors, export_usdz, convert_usda_to_usdc, export_usd_triplanar, export_usd_spatial_atlas
from spatial_merge import spatial_merge, print_spatial_mesh_stats
from usd_instancer import export_usd_instanced, export_usd_instanced_with_materials


def run_pipeline(
    input_path: str,
    output_path: str,
    resolution: float = 0.1,
    color_levels: int = 0,
    use_texture: bool = True,
    output_format: str = "usd",
    minecraft_mode: bool = False,
    uv_mode: str = "spatial",
    uv_scale: float = 1.0,
    atlas_size: int = 2048,
    pixels_per_voxel: int = 2,
    instance_mode: str = None,  # "single", "multi-material", or None for mesh mode
    cube_style: str = "solid",  # "solid", "beveled", "rounded" for instance mode
    shape: str = "cube",  # "cube", "sphere", "cross" for instance mode
    verbose: bool = True
) -> dict:
    """
    Run the complete pipeline.

    Args:
        input_path: Input PLY/3DGS file
        output_path: Output USD file
        resolution: Voxel size
        color_levels: Color quantization (0=original, 8/16/32 for quantization)
        use_texture: Use UV-mapped texture (True) or vertex colors (False)
        output_format: usd, usda, usdc, or usdz
        minecraft_mode: Apply Minecraft-style color continuity
        uv_mode: "spatial" (DEFAULT - best), "atlas" (color-based), "triplanar" (world-space)
        uv_scale: UV scale for triplanar mode
        atlas_size: Texture atlas size for spatial mode (default 1024)
        pixels_per_voxel: Pixels per voxel in spatial atlas (default 4)
        instance_mode: USD instancing mode - "single" (one instancer with displayColor),
                       "multi-material" (per-color materials), or None for merged mesh
        cube_style: Prototype cube style for instance mode - "solid", "beveled", "rounded"
        shape: Prototype shape for instance mode - "cube", "sphere", "cross"
        verbose: Print progress

    Returns:
        Dict with output file paths
    """
    results = {'input': input_path}

    # Step 1: Load
    if verbose:
        print(f"\n{'='*60}")
        print("STEP 1: Loading Point Cloud")
        print(f"{'='*60}")

    pc = load_ply(input_path)

    if verbose:
        print(f"  Points: {len(pc.positions):,}")
        print(f"  Has colors: {pc.colors is not None}")
        print(f"  Is 3DGS: {pc.scales is not None}")

    # Step 2: Voxelize
    if verbose:
        print(f"\n{'='*60}")
        print("STEP 2: Voxelization")
        print(f"{'='*60}")
        print(f"  Resolution: {resolution}")

    voxel_grid = voxelize(pc, resolution=resolution, color_levels=color_levels, minecraft_mode=minecraft_mode)

    if verbose:
        print(f"  Voxels: {len(voxel_grid.voxels):,}")

    # Check if using instance mode (skip meshing, export directly)
    if instance_mode:
        if verbose:
            print(f"\n{'='*60}")
            print(f"STEP 3: USD Instance Export ({instance_mode} mode)")
            print(f"{'='*60}")

        if instance_mode == "multi-material":
            output_files = export_usd_instanced_with_materials(
                voxel_grid.voxels,
                output_path,
                resolution=resolution,
                origin=voxel_grid.origin
            )
        else:  # "single" or default
            output_files = export_usd_instanced(
                voxel_grid.voxels,
                output_path,
                resolution=resolution,
                origin=voxel_grid.origin,
                cube_style=cube_style,
                color_mode="prototype",
                color_quantize=8,
                shape=shape
            )

        results.update(output_files)

        # Convert to USDC if requested
        if output_format == "usdc":
            usdc_path = convert_usda_to_usdc(output_files['usd'])
            results['usd'] = usdc_path

        if verbose:
            print(f"\n{'='*60}")
            print("COMPLETE (Instance Mode)")
            print(f"{'='*60}")
            print(f"Output: {results.get('usd', output_path)}")
            print(f"\n** USD PointInstancer provides GPU-accelerated rendering **")
            print(f"** Each voxel is an instance with per-instance color **")

        return results

    # Step 3: Meshing (spatial or greedy)
    if verbose:
        print(f"\n{'='*60}")
        print(f"STEP 3: Meshing ({uv_mode} mode)")
        print(f"{'='*60}")

    if uv_mode == "spatial":
        # NEW: Spatial merge with packed texture atlas (best quality)
        spatial_result = spatial_merge(
            voxel_grid.voxels,
            resolution=resolution,
            origin=voxel_grid.origin,
            atlas_size=atlas_size,
            pixels_per_voxel=pixels_per_voxel
        )
        if verbose:
            print_spatial_mesh_stats(spatial_result)
    else:
        # Original: Greedy mesh (color-based)
        mesh_result = greedy_mesh(
            voxel_grid.voxels,
            resolution=resolution,
            origin=voxel_grid.origin
        )
        if verbose:
            print_mesh_stats(mesh_result)

    # Step 4: Export USD
    if verbose:
        print(f"\n{'='*60}")
        print("STEP 4: USD Export")
        print(f"{'='*60}")

    if uv_mode == "spatial":
        # NEW: Export with spatial atlas
        output_files = export_usd_spatial_atlas(spatial_result, output_path)
        results.update(output_files)

        if output_format == "usdc":
            usdc_path = convert_usda_to_usdc(output_files['usd'])
            results['usd'] = usdc_path

    elif output_format == "usdz":
        # USDZ package
        usdz_path = export_usdz(mesh_result, output_path)
        results['usd'] = usdz_path
    elif use_texture:
        if uv_mode == "triplanar":
            output_files = export_usd_triplanar(mesh_result, output_path, uv_scale=uv_scale)
        else:
            output_files = export_usd_with_texture(mesh_result, output_path)
        results.update(output_files)

        # Convert to USDC if requested
        if output_format == "usdc":
            usdc_path = convert_usda_to_usdc(output_files['usd'])
            results['usd'] = usdc_path
    else:
        usd_path = export_usd_vertex_colors(mesh_result, output_path)
        results['usd'] = usd_path

    if verbose:
        print(f"\n{'='*60}")
        print("COMPLETE")
        print(f"{'='*60}")
        print(f"Output: {results.get('usd', output_path)}")
        if 'texture' in results:
            print(f"Texture: {results['texture']}")
            print(f"\n** To apply style transfer: Replace {os.path.basename(results['texture'])} with styled version **")

    return results


def main():
    parser = argparse.ArgumentParser(
        description="3DGS/PLY to Greedy-Meshed USD with Style Transfer Support",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Basic conversion (merged mesh with spatial atlas)
    python pipeline.py input.ply output.usda

    # Higher resolution
    python pipeline.py input.ply output.usda --resolution 0.05

    # USD INSTANCING (recommended for true voxel look):
    python pipeline.py input.ply output.usda --instance single
    python pipeline.py input.ply output.usda --instance multi-material

    # Instance mode with rounded cubes
    python pipeline.py input.ply output.usda --instance single --cube-style rounded

    # Instance mode with different shapes
    python pipeline.py input.ply output.usda --instance single --shape sphere
    python pipeline.py input.ply output.usda --instance single --shape cross

    # Without texture (vertex colors only)
    python pipeline.py input.ply output.usda --no-texture

Style Transfer Workflow:
    1. Run this pipeline to generate USD + color_atlas.png
    2. Apply AI style transfer to color_atlas.png
    3. Replace color_atlas.png with styled version
    4. USD automatically uses the new texture

Instance Mode Benefits:
    - GPU instancing: massive performance for millions of voxels
    - Per-voxel colors: each cube has its own color
    - True voxel aesthetic: individual cubes visible
    - USD native: leverages USD's scene description optimization
        """
    )

    parser.add_argument("input", help="Input PLY/3DGS file")
    parser.add_argument("output", help="Output USD file")

    parser.add_argument("--resolution", "-r", type=float, default=0.1,
                        help="Voxel resolution (default: 0.1)")

    parser.add_argument("--color-levels", "-c", type=int, default=0,
                        help="Color quantization levels for better merging (0=original colors, 8/16/32 for quantization)")

    parser.add_argument("--no-texture", action="store_true",
                        help="Use vertex colors instead of texture atlas")

    parser.add_argument("--format", "-f", choices=["usd", "usda", "usdc", "usdz"], default="usd",
                        help="Output format: usd (default), usda (ASCII), usdc (binary), usdz (packaged)")

    parser.add_argument("--minecraft", "-m", action="store_true",
                        help="Enable Minecraft-style color continuity (smoother color regions)")

    parser.add_argument("--uv-mode", choices=["spatial", "atlas", "triplanar"], default="spatial",
                        help="UV mode: spatial (DEFAULT - best quality), atlas (color-based), triplanar (world-space)")

    parser.add_argument("--atlas-size", type=int, default=2048,
                        help="Texture atlas size for spatial mode (default: 2048)")

    parser.add_argument("--pixels-per-voxel", type=int, default=2,
                        help="Pixels per voxel in spatial atlas (default: 2)")

    parser.add_argument("--uv-scale", type=float, default=1.0,
                        help="UV scale for triplanar mode (default: 1.0)")

    parser.add_argument("--instance", "-i", choices=["single", "multi-material"],
                        help="Use USD PointInstancer instead of merged mesh. "
                             "'single' = one instancer with displayColor, "
                             "'multi-material' = per-color materials")

    parser.add_argument("--cube-style", choices=["solid", "beveled", "rounded"], default="solid",
                        help="Cube prototype style for instance mode (default: solid)")

    parser.add_argument("--shape", "-s", choices=["cube", "sphere", "cross"], default="cube",
                        help="Prototype shape for instance mode (default: cube)")

    parser.add_argument("--quiet", "-q", action="store_true",
                        help="Suppress progress output")

    args = parser.parse_args()

    if not os.path.exists(args.input):
        print(f"Error: Input file not found: {args.input}")
        sys.exit(1)

    run_pipeline(
        input_path=args.input,
        output_path=args.output,
        resolution=args.resolution,
        color_levels=args.color_levels,
        use_texture=not args.no_texture,
        output_format=args.format,
        minecraft_mode=args.minecraft,
        uv_mode=args.uv_mode,
        uv_scale=args.uv_scale,
        atlas_size=args.atlas_size,
        pixels_per_voxel=args.pixels_per_voxel,
        instance_mode=args.instance,
        cube_style=args.cube_style,
        shape=args.shape,
        verbose=not args.quiet
    )


if __name__ == "__main__":
    main()
