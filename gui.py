"""
3DGS to USD Pipeline - GUI
==========================
Graphical interface for voxel conversion with instancing support
Includes SHARP PLY to XYZ conversion
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import threading
import os
import struct
from pathlib import Path
from typing import Tuple, Optional

from ply_loader import load_ply
from voxelizer import voxelize
from greedy_mesh import greedy_mesh, print_mesh_stats
from simple_exporter import export_usd_greedy_simple, export_usd_spatial_simple
from spatial_merge import spatial_merge, print_spatial_mesh_stats
from usd_instancer import export_usd_instanced
from usd_exporter import convert_usda_to_usdc


# ============== SHARP to XYZ Conversion ==============
SH_C0 = 0.28209479177387814

def sh_to_rgb(f_dc_0: float, f_dc_1: float, f_dc_2: float) -> Tuple[int, int, int]:
    """Convert spherical harmonics DC component to RGB (0-255)."""
    r = max(0.0, min(1.0, 0.5 + SH_C0 * f_dc_0))
    g = max(0.0, min(1.0, 0.5 + SH_C0 * f_dc_1))
    b = max(0.0, min(1.0, 0.5 + SH_C0 * f_dc_2))
    return int(r * 255), int(g * 255), int(b * 255)

def parse_ply_header(file_path: str) -> dict:
    """Parse PLY file header and return metadata."""
    with open(file_path, 'rb') as f:
        elements = []
        current_element = None
        format_type = None

        while True:
            line = f.readline()
            decoded = line.decode('utf-8').strip()

            if decoded.startswith('format'):
                format_type = decoded.split()[1]
            elif decoded.startswith('element'):
                parts = decoded.split()
                current_element = {
                    'name': parts[1],
                    'count': int(parts[2]),
                    'properties': []
                }
                elements.append(current_element)
            elif decoded.startswith('property'):
                parts = decoded.split()
                prop_type = parts[1]
                prop_name = parts[2]
                current_element['properties'].append((prop_name, prop_type))
            elif decoded == 'end_header':
                header_size = f.tell()
                break

        return {
            'elements': elements,
            'header_size': header_size,
            'format': format_type
        }

def get_type_format(prop_type: str) -> Tuple[str, int]:
    """Get struct format character and size for PLY property type."""
    type_map = {
        'float': ('f', 4), 'float32': ('f', 4),
        'double': ('d', 8), 'float64': ('d', 8),
        'uchar': ('B', 1), 'uint8': ('B', 1),
        'char': ('b', 1), 'int8': ('b', 1),
        'ushort': ('H', 2), 'uint16': ('H', 2),
        'short': ('h', 2), 'int16': ('h', 2),
        'uint': ('I', 4), 'uint32': ('I', 4),
        'int': ('i', 4), 'int32': ('i', 4),
    }
    return type_map.get(prop_type, ('f', 4))

def convert_ply_to_xyz(input_path: str, output_path: Optional[str] = None, progress_callback=None) -> str:
    """Convert SHARP 3DGS PLY file to XYZ point cloud format."""
    if output_path is None:
        output_path = os.path.splitext(input_path)[0] + '.xyz'

    metadata = parse_ply_header(input_path)
    elements = metadata['elements']

    vertex_elem = None
    for elem in elements:
        if elem['name'] == 'vertex':
            vertex_elem = elem
            break

    if vertex_elem is None:
        raise ValueError("No vertex element found in PLY file")

    vertex_count = vertex_elem['count']
    properties = vertex_elem['properties']

    format_string = '<'
    bytes_per_vertex = 0
    for prop_name, prop_type in properties:
        fmt_char, size = get_type_format(prop_type)
        format_string += fmt_char
        bytes_per_vertex += size

    with open(input_path, 'rb') as f:
        f.seek(metadata['header_size'])
        vertex_data_size = vertex_count * bytes_per_vertex
        binary_data = f.read(vertex_data_size)

    if len(binary_data) != vertex_data_size:
        raise ValueError(f"Expected {vertex_data_size} bytes, got {len(binary_data)}")

    prop_indices = {name: i for i, (name, _) in enumerate(properties)}
    x_idx = prop_indices.get('x', 0)
    y_idx = prop_indices.get('y', 1)
    z_idx = prop_indices.get('z', 2)
    f_dc_0_idx = prop_indices.get('f_dc_0')
    f_dc_1_idx = prop_indices.get('f_dc_1')
    f_dc_2_idx = prop_indices.get('f_dc_2')
    has_color = f_dc_0_idx is not None

    with open(output_path, 'w') as f_out:
        for i in range(vertex_count):
            offset = i * bytes_per_vertex
            vertex_bytes = binary_data[offset:offset + bytes_per_vertex]
            vertex_data = struct.unpack(format_string, vertex_bytes)

            x = vertex_data[x_idx]
            y = vertex_data[y_idx]
            z = vertex_data[z_idx]

            if has_color:
                f_dc_0 = vertex_data[f_dc_0_idx]
                f_dc_1 = vertex_data[f_dc_1_idx]
                f_dc_2 = vertex_data[f_dc_2_idx]
                r, g, b = sh_to_rgb(f_dc_0, f_dc_1, f_dc_2)
            else:
                r, g, b = 128, 128, 128

            f_out.write(f"{x} {y} {z} {r} {g} {b}\n")

            if progress_callback and (i + 1) % 50000 == 0:
                progress_callback(i + 1, vertex_count)

    return output_path, vertex_count, has_color


# ============== Main GUI ==============
class PipelineGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("3DGS/PLY → Voxel USD Converter")
        self.root.geometry("750x750")
        self.root.resizable(True, True)

        # Variables
        self.input_path = tk.StringVar()
        self.output_path = tk.StringVar()
        self.resolution = tk.DoubleVar(value=0.1)
        self.minecraft_mode = tk.BooleanVar(value=False)

        # New variables - USDC only
        self.export_mode = tk.StringVar(value="instance")
        self.shape = tk.StringVar(value="cube")
        self.color_quantize = tk.IntVar(value=8)

        # SHARP conversion variables
        self.sharp_input_path = tk.StringVar()
        self.sharp_output_path = tk.StringVar()

        self.create_widgets()

    def create_widgets(self):
        # Create notebook for tabs
        notebook = ttk.Notebook(self.root)
        notebook.pack(fill="both", expand=True, padx=10, pady=10)

        # Tab 1: Main Converter
        main_tab = ttk.Frame(notebook, padding=10)
        notebook.add(main_tab, text="PLY → USD Converter")

        # Tab 2: SHARP Converter
        sharp_tab = ttk.Frame(notebook, padding=10)
        notebook.add(sharp_tab, text="SHARP → XYZ")

        self.create_main_tab(main_tab)
        self.create_sharp_tab(sharp_tab)

    def create_main_tab(self, parent):
        main = parent
        main.columnconfigure(1, weight=1)

        row = 0

        # Title
        ttk.Label(main, text="PLY → Voxel USD Converter",
                  font=('Arial', 14, 'bold')).grid(row=row, column=0, columnspan=3, pady=(0, 15))
        row += 1

        # Input
        ttk.Label(main, text="Input PLY:").grid(row=row, column=0, sticky="w", pady=5)
        ttk.Entry(main, textvariable=self.input_path, width=50).grid(row=row, column=1, sticky="ew", padx=5)
        ttk.Button(main, text="Browse", command=self.browse_input).grid(row=row, column=2)
        row += 1

        # Output
        ttk.Label(main, text="Output USD:").grid(row=row, column=0, sticky="w", pady=5)
        ttk.Entry(main, textvariable=self.output_path, width=50).grid(row=row, column=1, sticky="ew", padx=5)
        ttk.Button(main, text="Browse", command=self.browse_output).grid(row=row, column=2)
        row += 1

        ttk.Separator(main, orient="horizontal").grid(row=row, column=0, columnspan=3, sticky="ew", pady=10)
        row += 1

        # === EXPORT MODE ===
        mode_frame = ttk.LabelFrame(main, text="Export Mode", padding=8)
        mode_frame.grid(row=row, column=0, columnspan=3, sticky="ew", pady=5)

        ttk.Radiobutton(mode_frame, text="USD Instance (GPU optimized, true voxel look)",
                        variable=self.export_mode, value="instance",
                        command=self.on_mode_change).pack(anchor="w")
        ttk.Radiobutton(mode_frame, text="Merged Geometry (single mesh)",
                        variable=self.export_mode, value="merge",
                        command=self.on_mode_change).pack(anchor="w")
        row += 1

        # === INSTANCE OPTIONS ===
        self.instance_frame = ttk.LabelFrame(main, text="Instance Options", padding=8)
        self.instance_frame.grid(row=row, column=0, columnspan=3, sticky="ew", pady=5)

        shape_row = ttk.Frame(self.instance_frame)
        shape_row.pack(fill="x", pady=3)
        ttk.Label(shape_row, text="Shape:").pack(side="left")
        for val, txt in [("cube", "Cube"), ("sphere", "Sphere"), ("cross", "Cross")]:
            ttk.Radiobutton(shape_row, text=txt, variable=self.shape, value=val).pack(side="left", padx=8)

        quant_row = ttk.Frame(self.instance_frame)
        quant_row.pack(fill="x", pady=3)
        ttk.Label(quant_row, text="Color Quantize:").pack(side="left")
        for val, txt in [(8, "8"), (16, "16"), (32, "32"), (0, "None")]:
            ttk.Radiobutton(quant_row, text=txt, variable=self.color_quantize, value=val).pack(side="left", padx=5)
        row += 1

        # === VOXEL SETTINGS ===
        voxel_frame = ttk.LabelFrame(main, text="Voxel Settings", padding=8)
        voxel_frame.grid(row=row, column=0, columnspan=3, sticky="ew", pady=5)

        res_row = ttk.Frame(voxel_frame)
        res_row.pack(fill="x", pady=3)
        ttk.Label(res_row, text="Resolution:").pack(side="left")
        self.res_scale = ttk.Scale(res_row, from_=0.02, to=0.3, variable=self.resolution,
                                   orient="horizontal", length=180, command=self.update_res_label)
        self.res_scale.pack(side="left", padx=10)
        self.res_label = ttk.Label(res_row, text="0.10", width=5)
        self.res_label.pack(side="left")

        ttk.Checkbutton(voxel_frame, text="Minecraft-style color continuity",
                        variable=self.minecraft_mode).pack(anchor="w", pady=3)
        row += 1

        ttk.Separator(main, orient="horizontal").grid(row=row, column=0, columnspan=3, sticky="ew", pady=10)
        row += 1

        # Progress
        self.progress = ttk.Progressbar(main, mode='indeterminate', length=400)
        self.progress.grid(row=row, column=0, columnspan=3, pady=8)
        row += 1

        self.status = ttk.Label(main, text="Ready", foreground="gray")
        self.status.grid(row=row, column=0, columnspan=3)
        row += 1

        # Stats
        self.stats_frame = ttk.LabelFrame(main, text="Statistics", padding=8)
        self.stats_frame.grid(row=row, column=0, columnspan=3, sticky="ew", pady=10)
        self.stats_label = ttk.Label(self.stats_frame, text="", justify="left")
        self.stats_label.pack(anchor="w")
        row += 1

        # Buttons
        btn_frame = ttk.Frame(main)
        btn_frame.grid(row=row, column=0, columnspan=3, pady=10)

        ttk.Button(btn_frame, text="Convert", command=self.run_conversion).pack(side="left", padx=10)
        ttk.Button(btn_frame, text="Open Output Folder", command=self.open_folder).pack(side="left", padx=10)

        self.on_mode_change()

    def create_sharp_tab(self, parent):
        main = parent
        main.columnconfigure(1, weight=1)

        row = 0

        # Title
        ttk.Label(main, text="SHARP 3DGS PLY → XYZ Converter",
                  font=('Arial', 14, 'bold')).grid(row=row, column=0, columnspan=3, pady=(0, 15))
        row += 1

        # Description
        desc = ttk.Label(main, text="Convert Apple SHARP 3D Gaussian Splatting PLY files to standard XYZ point cloud format.\n"
                                    "Extracts position (x,y,z) and converts SH coefficients to RGB colors.",
                         foreground="gray", justify="left")
        desc.grid(row=row, column=0, columnspan=3, sticky="w", pady=(0, 15))
        row += 1

        # Input
        ttk.Label(main, text="Input PLY:").grid(row=row, column=0, sticky="w", pady=5)
        ttk.Entry(main, textvariable=self.sharp_input_path, width=50).grid(row=row, column=1, sticky="ew", padx=5)
        ttk.Button(main, text="Browse", command=self.browse_sharp_input).grid(row=row, column=2)
        row += 1

        # Output
        ttk.Label(main, text="Output XYZ:").grid(row=row, column=0, sticky="w", pady=5)
        ttk.Entry(main, textvariable=self.sharp_output_path, width=50).grid(row=row, column=1, sticky="ew", padx=5)
        ttk.Button(main, text="Browse", command=self.browse_sharp_output).grid(row=row, column=2)
        row += 1

        ttk.Separator(main, orient="horizontal").grid(row=row, column=0, columnspan=3, sticky="ew", pady=15)
        row += 1

        # Progress
        self.sharp_progress = ttk.Progressbar(main, mode='determinate', length=400)
        self.sharp_progress.grid(row=row, column=0, columnspan=3, pady=8)
        row += 1

        self.sharp_status = ttk.Label(main, text="Ready", foreground="gray")
        self.sharp_status.grid(row=row, column=0, columnspan=3)
        row += 1

        # Stats
        self.sharp_stats_frame = ttk.LabelFrame(main, text="Conversion Info", padding=8)
        self.sharp_stats_frame.grid(row=row, column=0, columnspan=3, sticky="ew", pady=15)
        self.sharp_stats_label = ttk.Label(self.sharp_stats_frame, text="", justify="left")
        self.sharp_stats_label.pack(anchor="w")
        row += 1

        # Buttons
        btn_frame = ttk.Frame(main)
        btn_frame.grid(row=row, column=0, columnspan=3, pady=10)

        ttk.Button(btn_frame, text="Convert to XYZ", command=self.run_sharp_conversion).pack(side="left", padx=10)
        ttk.Button(btn_frame, text="Convert & Load to USD Tab", command=self.convert_and_load).pack(side="left", padx=10)
        ttk.Button(btn_frame, text="Open Output Folder", command=self.open_sharp_folder).pack(side="left", padx=10)

    # ========== Main Tab Methods ==========
    def on_mode_change(self):
        if self.export_mode.get() == "instance":
            self.instance_frame.grid()
        else:
            self.instance_frame.grid_remove()

    def update_res_label(self, *args):
        self.res_label.config(text=f"{self.resolution.get():.2f}")

    def browse_input(self):
        path = filedialog.askopenfilename(
            title="Select PLY File",
            filetypes=[("PLY files", "*.ply"), ("XYZ files", "*.xyz"), ("All files", "*.*")]
        )
        if path:
            self.input_path.set(path)
            base = os.path.splitext(path)[0]
            self.output_path.set(base + "_voxel.usdc")

    def browse_output(self):
        path = filedialog.asksaveasfilename(
            title="Save USD File",
            defaultextension=".usdc",
            filetypes=[("USD Binary", "*.usdc"), ("All files", "*.*")]
        )
        if path:
            self.output_path.set(path)

    def open_folder(self):
        output = self.output_path.get()
        if output:
            folder = os.path.dirname(output) or '.'
            if os.path.exists(folder):
                os.startfile(folder)

    def run_conversion(self):
        if not self.input_path.get():
            messagebox.showerror("Error", "Please select an input PLY file")
            return
        if not self.output_path.get():
            messagebox.showerror("Error", "Please specify an output path")
            return

        thread = threading.Thread(target=self._run_thread)
        thread.start()

    def _run_thread(self):
        try:
            self.progress.start()
            self.stats_label.config(text="")

            self.status.config(text="Loading point cloud...", foreground="blue")
            pc = load_ply(self.input_path.get())
            points_count = len(pc.positions)

            self.status.config(text=f"Voxelizing {points_count:,} points...")
            grid = voxelize(
                pc,
                resolution=self.resolution.get(),
                color_levels=0,
                minecraft_mode=self.minecraft_mode.get()
            )
            voxel_count = len(grid.voxels)

            if self.export_mode.get() == "instance":
                self.status.config(text=f"Creating USD instances for {voxel_count:,} voxels...")

                output_files = export_usd_instanced(
                    grid.voxels,
                    self.output_path.get(),
                    resolution=self.resolution.get(),
                    origin=grid.origin,
                    color_mode="prototype",
                    color_quantize=self.color_quantize.get(),
                    shape=self.shape.get()
                )

                self.status.config(text="Converting to binary USDC...")
                output_path = convert_usda_to_usdc(output_files['usd'])

                self.progress.stop()

                quant = self.color_quantize.get()
                if quant > 0:
                    unique_colors = min(quant ** 3, voxel_count)
                else:
                    unique_colors = len(set(grid.voxels.values()))

                stats = f"""Input points: {points_count:,}
Voxels (instances): {voxel_count:,}
Shape: {self.shape.get()}
Color prototypes: ~{unique_colors}
Format: USDC (Binary)
Mode: USD PointInstancer"""
            else:
                self.status.config(text=f"Spatial merging {voxel_count:,} voxels...")
                mesh_result = spatial_merge(grid.voxels, grid.resolution, grid.origin)

                self.status.config(text="Exporting USD...")
                usda_path = export_usd_spatial_simple(mesh_result, self.output_path.get())

                self.status.config(text="Converting to binary USDC...")
                output_path = convert_usda_to_usdc(usda_path)

                self.progress.stop()

                reduction = mesh_result.reduction_ratio * 100
                orig_faces = mesh_result.original_voxel_count * 6
                visible_faces = mesh_result.visible_face_count

                stats = f"""Input points: {points_count:,}
Voxels: {voxel_count:,}
Merged boxes: {mesh_result.merged_box_count:,} ({reduction:.1f}% reduction)
Faces: {orig_faces:,} → {visible_faces:,}
Format: USDC (Binary)
Mode: Merged Geometry"""

            self.stats_label.config(text=stats)
            self.status.config(text="Done!", foreground="green")

            if os.path.exists(output_path):
                size_mb = os.path.getsize(output_path) / (1024 * 1024)
                size_str = f"\nFile size: {size_mb:.2f} MB"
            else:
                size_str = ""

            messagebox.showinfo("Success", f"Exported to:\n{output_path}{size_str}")
        except Exception as e:
            self.progress.stop()
            self.status.config(text=f"Error: {str(e)}", foreground="red")
            messagebox.showerror("Error", str(e))

    # ========== SHARP Tab Methods ==========
    def browse_sharp_input(self):
        path = filedialog.askopenfilename(
            title="Select SHARP PLY File",
            filetypes=[("PLY files", "*.ply"), ("All files", "*.*")]
        )
        if path:
            self.sharp_input_path.set(path)
            base = os.path.splitext(path)[0]
            self.sharp_output_path.set(base + '.xyz')

    def browse_sharp_output(self):
        path = filedialog.asksaveasfilename(
            title="Save XYZ File",
            defaultextension=".xyz",
            filetypes=[("XYZ files", "*.xyz"), ("All files", "*.*")]
        )
        if path:
            self.sharp_output_path.set(path)

    def open_sharp_folder(self):
        output = self.sharp_output_path.get()
        if output:
            folder = os.path.dirname(output) or '.'
            if os.path.exists(folder):
                os.startfile(folder)

    def run_sharp_conversion(self):
        if not self.sharp_input_path.get():
            messagebox.showerror("Error", "Please select an input PLY file")
            return

        thread = threading.Thread(target=self._run_sharp_thread)
        thread.start()

    def _update_sharp_progress(self, current, total):
        progress = (current / total) * 100
        self.sharp_progress['value'] = progress
        self.sharp_status.config(text=f"Processing {current:,}/{total:,} vertices...")

    def _run_sharp_thread(self):
        try:
            self.sharp_progress['value'] = 0
            self.sharp_stats_label.config(text="")
            self.sharp_status.config(text="Converting...", foreground="blue")

            output_path, vertex_count, has_color = convert_ply_to_xyz(
                self.sharp_input_path.get(),
                self.sharp_output_path.get(),
                progress_callback=self._update_sharp_progress
            )

            self.sharp_progress['value'] = 100
            self.sharp_status.config(text="Done!", foreground="green")

            if os.path.exists(output_path):
                size_mb = os.path.getsize(output_path) / (1024 * 1024)
            else:
                size_mb = 0

            stats = f"""Input: {os.path.basename(self.sharp_input_path.get())}
Output: {os.path.basename(output_path)}
Vertices: {vertex_count:,}
Has color data: {'Yes' if has_color else 'No'}
Output size: {size_mb:.2f} MB"""

            self.sharp_stats_label.config(text=stats)

            messagebox.showinfo("Success", f"Converted to:\n{output_path}\n\nVertices: {vertex_count:,}")
        except Exception as e:
            self.sharp_progress['value'] = 0
            self.sharp_status.config(text=f"Error: {str(e)}", foreground="red")
            messagebox.showerror("Error", str(e))

    def convert_and_load(self):
        """Convert SHARP PLY to XYZ and load it into the main converter tab."""
        if not self.sharp_input_path.get():
            messagebox.showerror("Error", "Please select an input PLY file")
            return

        def _thread():
            try:
                self.sharp_progress['value'] = 0
                self.sharp_stats_label.config(text="")
                self.sharp_status.config(text="Converting...", foreground="blue")

                output_path, vertex_count, has_color = convert_ply_to_xyz(
                    self.sharp_input_path.get(),
                    self.sharp_output_path.get(),
                    progress_callback=self._update_sharp_progress
                )

                self.sharp_progress['value'] = 100
                self.sharp_status.config(text="Done! Loading to USD tab...", foreground="green")

                # Load into main tab
                self.input_path.set(output_path)
                base = os.path.splitext(output_path)[0]
                self.output_path.set(base + "_voxel.usdc")

                stats = f"""Converted and loaded: {os.path.basename(output_path)}
Vertices: {vertex_count:,}
Ready for USD conversion in main tab."""
                self.sharp_stats_label.config(text=stats)

                messagebox.showinfo("Success",
                    f"Converted to XYZ and loaded to USD converter tab.\n\n"
                    f"File: {output_path}\n"
                    f"Vertices: {vertex_count:,}\n\n"
                    f"Switch to 'PLY → USD Converter' tab to continue.")

            except Exception as e:
                self.sharp_progress['value'] = 0
                self.sharp_status.config(text=f"Error: {str(e)}", foreground="red")
                messagebox.showerror("Error", str(e))

        thread = threading.Thread(target=_thread)
        thread.start()


def main():
    root = tk.Tk()
    style = ttk.Style()
    style.theme_use('clam')
    app = PipelineGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
