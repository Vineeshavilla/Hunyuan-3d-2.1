import sys
import os
import argparse

sys.path.insert(0, './hy3dshape')
sys.path.insert(0, './hy3dpaint')

import numpy as np
from PIL import Image
from hy3dshape.rembg import BackgroundRemover
from hy3dshape.pipelines import Hunyuan3DDiTFlowMatchingPipeline
import trimesh

try:
    from torchvision_fix import apply_fix
    apply_fix()
except ImportError:
    print("Warning: torchvision_fix module not found, proceeding without compatibility fix")                                      
except Exception as e:
    print(f"Warning: Failed to apply torchvision fix: {e}")


def _connect_disconnected_components(mesh, scale_factor=1e-4):
    """
    Add minimal bridge geometry between disconnected components so the mesh
    becomes one topologically connected component. Maya will then select the
    entire mesh (yellow) on double-click. Bridges are tiny to avoid visible change.
    """
    from scipy.spatial import cKDTree
    components = mesh.split(only_watertight=False)
    if len(components) <= 1:
        return mesh
    n_comp = len(components)
    all_verts = list(mesh.vertices)
    all_faces = list(mesh.faces)
    tree_full = cKDTree(mesh.vertices)
    # For each component after the first, connect it to the first via closest vertices
    for i in range(1, n_comp):
        v0 = components[0].vertices
        vi = components[i].vertices
        tree0 = cKDTree(v0)
        treei = cKDTree(vi)
        d_vi_to_v0, ji = tree0.query(vi, k=1)
        d_v0_to_vi, j0 = treei.query(v0, k=1)
        best_i = int(np.argmin(d_vi_to_v0))
        best_0 = int(np.argmin(d_v0_to_vi))
        if d_vi_to_v0[best_i] <= d_v0_to_vi[best_0]:
            qi = vi[best_i]
            p0 = v0[int(np.asarray(ji[best_i]).flat[0])]
        else:
            p0 = v0[best_0]
            qi = vi[int(np.asarray(j0[best_0]).flat[0])]
        _, idx_p = tree_full.query(np.array(p0).reshape(1, -1), k=1)
        _, idx_q = tree_full.query(np.array(qi).reshape(1, -1), k=1)
        idx_p, idx_q = int(idx_p[0]), int(idx_q[0])
        mid = (np.asarray(p0) + np.asarray(qi)) * 0.5
        dist = float(np.linalg.norm(np.asarray(p0) - np.asarray(qi)))
        eps = max(dist * scale_factor, 1e-6)
        edge = np.asarray(qi) - np.asarray(p0)
        n = np.array([1.0, 0.0, 0.0]) if np.abs(edge[0]) < 1e-9 else np.cross(edge, [0, 1, 0])
        n = n / (np.linalg.norm(n) + 1e-9)
        v_mid_up = mid + eps * n
        v_mid_dn = mid - eps * n
        base = len(all_verts)
        all_verts.append(v_mid_up)
        all_verts.append(v_mid_dn)
        all_faces.append([idx_p, idx_q, base])
        all_faces.append([idx_q, idx_p, base + 1])
    return trimesh.Trimesh(vertices=np.array(all_verts), faces=np.array(all_faces))


# Parse command-line arguments
parser = argparse.ArgumentParser(
    description='Generate 3D mesh from 2D image using Hunyuan3D 2.1',
    formatter_class=argparse.RawDescriptionHelpFormatter,
    epilog="""
Examples:
  python demo.py --image my_photo.png --output my_model.glb
  python demo.py -i assets/demo.png -o result.obj
  python demo.py --image inputs/car.png --output car_mesh.glb
  
  # High quality settings:
  python demo.py --image my_photo.png --steps 75 --octree-res 512 --chunks 10000
  
  # Ultra high quality (needs more VRAM):
  python demo.py --image my_photo.png --steps 100 --octree-res 768 --chunks 15000
    """
)
parser.add_argument(
    '--image', '-i',
    type=str,
    default='assets/demo.png',
    help='Path to input image file (default: assets/demo.png)'
)
parser.add_argument(
    '--output', '-o',
    type=str,
    default=None,
    help='Path to output mesh file (default: same as input image name with .glb extension)'
)
parser.add_argument(
    '--steps',
    type=int,
    default=75,
    help='Number of diffusion inference steps (default: 75, higher = better quality but slower, try 75-100)'
)
parser.add_argument(
    '--octree-res',
    type=int,
    default=768,
    help='Octree resolution for mesh generation (default: 768, higher = more detail but slower, try 512-768)'
)
parser.add_argument(
    '--guidance',
    type=float,
    default=7.5,
    help='Guidance scale for image conditioning (default: 7.5, range: 3.0-7.5)'
)
parser.add_argument(
    '--chunks',
    type=int,
    default=15000,
    help='Number of processing chunks (default: 15000, higher = better quality but more VRAM, try 10000-15000)'
)
parser.add_argument(
    '--mc-level',
    type=float,
    default=0.0,
    help='Marching cubes threshold level (default: 0.0, try -1/512 for tighter surfaces)'
)
parser.add_argument(
    '--mc-algo',
    type=str,
    default=None,
    choices=['mc', 'dmc'],
    help='Marching cubes algorithm (default: auto, options: mc, dmc)'
)
args = parser.parse_args()

# Set output path if not provided
if args.output is None:
    base_name = os.path.splitext(os.path.basename(args.image))[0]
    args.output = f'{base_name}.glb'

# Validate input image exists
if not os.path.exists(args.image):
    print(f"ERROR: Image file not found: {args.image}")
    sys.exit(1)

print(f"Input image: {args.image}")
print(f"Output mesh: {args.output}")
print("Loading model...")

# Generate 3D mesh from image
model_path = 'tencent/Hunyuan3D-2.1'
pipeline_shapegen = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(model_path)

print("Processing image...")
image = Image.open(args.image).convert("RGBA")
if image.mode == 'RGB':
    print("Removing background...")
    rembg = BackgroundRemover()
    image = rembg(image)

print("Generating 3D mesh (this may take a minute)...")
print(f"  Quality settings:")
print(f"    - Inference steps: {args.steps}")
print(f"    - Octree resolution: {args.octree_res}")
print(f"    - Guidance scale: {args.guidance}")
print(f"    - Processing chunks: {args.chunks}")
if args.mc_algo:
    print(f"    - MC algorithm: {args.mc_algo}")

# Pipeline returns List[List[Trimesh]]; take first batch (batch size usually 1).
output = pipeline_shapegen(
    image=image,
    num_inference_steps=args.steps,
    octree_resolution=args.octree_res,
    guidance_scale=args.guidance,
    num_chunks=args.chunks,
    mc_level=args.mc_level,
    mc_algo=args.mc_algo,
)

# Handle pipeline output structure
if isinstance(output, list) and len(output) > 0:
    raw_mesh = output[0]  # Take first batch
    # If batch contains single mesh, extract it
    if isinstance(raw_mesh, list) and len(raw_mesh) == 1 and isinstance(raw_mesh[0], trimesh.Trimesh):
        raw_mesh = raw_mesh[0]
else:
    raw_mesh = output

print(f"Pipeline returned: {type(raw_mesh).__name__}")

# Merge all separate mesh objects into a single mesh object for Maya.
# This ensures Maya treats it as one selectable object on double-click.
# Note: Disconnected shells within a single mesh will remain, but all separate objects are merged.
print("Processing mesh for Maya compatibility...")
if isinstance(raw_mesh, trimesh.Scene):
    # Scene contains multiple separate geometries - merge them all
    parts = [g for g in raw_mesh.geometry.values() if isinstance(g, trimesh.Trimesh)]
    if len(parts) > 1:
        print(f"  Merging {len(parts)} separate mesh objects from Scene...")
        mesh = trimesh.util.concatenate(parts)
    elif len(parts) == 1:
        mesh = parts[0]
    else:
        raise RuntimeError("No valid mesh geometry found in Scene.")
elif isinstance(raw_mesh, list):
    # List of separate mesh objects - merge them all
    parts = [m for m in raw_mesh if isinstance(m, trimesh.Trimesh)]
    if len(parts) > 1:
        print(f"  Merging {len(parts)} separate mesh objects from list...")
        mesh = trimesh.util.concatenate(parts)
    elif len(parts) == 1:
        mesh = parts[0]
    else:
        raise RuntimeError("No valid mesh geometry found in list.")
elif isinstance(raw_mesh, trimesh.Trimesh):
    # Single mesh object - use it directly without splitting
    # This preserves the mesh structure and Maya will treat it as one object
    mesh = raw_mesh
    print("  Using single mesh object (preserving structure)")
else:
    raise RuntimeError(f"Unexpected mesh type: {type(raw_mesh)}")

# Clean up for cleaner export (merge duplicate vertices, remove degenerate faces)
print("  Cleaning mesh (merging duplicate vertices, removing degenerate faces)...")
mesh.merge_vertices(merge_tex=True, merge_norm=True)
mesh.remove_duplicate_faces()
mesh.remove_degenerate_faces()

# Connect disconnected components so Maya selects the entire mesh (yellow) on double-click
components_before = len(mesh.split(only_watertight=False))
if components_before > 1:
    print(f"  Connecting {components_before} disconnected components into one for Maya...")
    mesh = _connect_disconnected_components(mesh, scale_factor=1e-5)
    mesh.remove_degenerate_faces()

# Verify final mesh stats
print(f"  Final mesh: {len(mesh.vertices)} vertices, {len(mesh.faces)} faces")

print(f"Exporting mesh to {args.output}...")

# For OBJ format, ensure single object declaration for Maya compatibility
if args.output.lower().endswith('.obj'):
    # Compute normals if not present
    if not hasattr(mesh.visual, 'vertex_normals') or mesh.visual.vertex_normals is None:
        if not hasattr(mesh, 'vertex_normals') or mesh.vertex_normals is None:
            mesh.fix_normals()  # Compute normals
    
    # Manually write OBJ to ensure single object/group declaration
    # This ensures Maya imports it as one unified object
    obj_name = os.path.splitext(os.path.basename(args.output))[0]
    with open(args.output, 'w') as f:
        f.write(f"# Exported mesh - single unified object for Maya\n")
        f.write(f"o {obj_name}\n")
        f.write(f"g {obj_name}\n")
        
        # Write vertices
        for v in mesh.vertices:
            f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        
        # Write vertex normals
        normals = None
        if hasattr(mesh.visual, 'vertex_normals') and mesh.visual.vertex_normals is not None:
            normals = mesh.visual.vertex_normals
        elif hasattr(mesh, 'vertex_normals') and mesh.vertex_normals is not None:
            normals = mesh.vertex_normals
        
        if normals is not None and len(normals) == len(mesh.vertices):
            for n in normals:
                f.write(f"vn {n[0]:.6f} {n[1]:.6f} {n[2]:.6f}\n")
        
        # Write faces - all in one group, no splitting
        # OBJ uses 1-based indexing
        for face in mesh.faces:
            if len(face) == 3:
                v1, v2, v3 = face[0] + 1, face[1] + 1, face[2] + 1
                if normals is not None and len(normals) == len(mesh.vertices):
                    # Include normals: f v1//vn1 v2//vn2 v3//vn3
                    f.write(f"f {v1}//{v1} {v2}//{v2} {v3}//{v3}\n")
                else:
                    # No normals: f v1 v2 v3
                    f.write(f"f {v1} {v2} {v3}\n")
    
    print("  Exported as OBJ with single unified object declaration")
    print("  All faces are in one object/group for Maya compatibility")
else:
    # Use trimesh export for other formats (GLB, PLY, etc.)
    mesh.export(args.output)

print(f"✓ Mesh generation completed! Mesh saved to {args.output}")
print(f"  Note: In Maya, double-click should select the entire mesh as one object.")
