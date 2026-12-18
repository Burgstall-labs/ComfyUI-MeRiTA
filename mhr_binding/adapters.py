"""Source contract of the generated mesh: what is known about its axes, units and frame."""
from .glb import load_generated_glb


def load_pixal3d_mesh(path):
    return load_generated_glb(path, "pixal3d", {
        "adapter": "Pixal3DAdapter",
        "coordinate_system": {"handedness": "right", "up_axis": "Y", "units": "normalized_model_space"},
        "coordinate_space": "normalized_object",
        "alignment_priority": ["model_transform", "body_joints", "similarity_icp"],
    })
