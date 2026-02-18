import os
import shutil
from datetime import datetime
import yaml
import numpy as np
def create_run(args):
    run_id = datetime.now().strftime("run_%Y_%m_%d_%H_%M_%S")
    run_dir = os.path.join("runs", run_id)

    inputs_dir = os.path.join(run_dir, "inputs")
    outputs_dir = os.path.join(run_dir, "outputs")

    os.makedirs(inputs_dir, exist_ok=True)
    os.makedirs(outputs_dir, exist_ok=True)

    # Save config
    config = vars(args)
    with open(os.path.join(run_dir, "config.yaml"), "w") as f:
        yaml.safe_dump(config, f)

    # Copy input image
    input_dst = os.path.join(inputs_dir, os.path.basename(args.image))
    shutil.copy(args.image, input_dst)

    return {
        "run_id": run_id,
        "run_dir": run_dir,
        "input_image": input_dst,
        "outputs_dir": outputs_dir
    }
def generate_validation(mesh):
    vertices = mesh.vertices
    faces = mesh.faces

    has_nan_vertices = np.isnan(vertices).any()

    components = mesh.split(only_watertight=False)

    validation = {
        "vertex_count": int(len(vertices)),
        "face_count": int(len(faces)),
        "connected_components": len(components),
        "is_watertight": bool(mesh.is_watertight),
        "has_nan_vertices": bool(has_nan_vertices),
        "is_volume": bool(mesh.is_volume),
    }

    # Simple validity rule (can evolve later)
    validation["valid"] = (
        validation["vertex_count"] > 0 and
        validation["face_count"] > 0 and
        not validation["has_nan_vertices"]
    )

    return validation
