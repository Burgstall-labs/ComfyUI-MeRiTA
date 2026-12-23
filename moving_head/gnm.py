"""Reader for the model files of Google's GNM head model (Apache-2.0, https://github.com/google/GNM).

Only what the moving head needs: neutral-pose shapes, vertex groups, texture coordinates, and the two face detectors.
The region cropping and the repeated face search follow the reference implementation, so the numbers stay the same.
Files are read from a local folder; nothing is downloaded.
"""

from functools import lru_cache
import json
import os
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

SHAPE, SHAPE_OPENXR = "gnm_head.npz", "gnm_openxr_head.npz"
LANDMARKS, REGRESSOR = "landmarks", "gmr"
TILES = (
    ("skin",),
    ("left_eye", "eye_interiors"),
    ("left_eye", "eye_exteriors"),
    ("right_eye", "eye_interiors"),
    ("right_eye", "eye_exteriors"),
    ("upper_teeth_and_gums", "lower_teeth_and_gums"),
    ("tongue",),
)


def missing_files(folder):
    folder = Path(folder)
    names = [SHAPE, SHAPE_OPENXR] + [f"{d}/{f}" for d in (LANDMARKS, REGRESSOR) for f in ("model.tflite", "metadata.json")]
    return [n for n in names if not (folder / n).is_file()]


class Shape:
    """GNM head in its rest pose: vertices = template + identity basis + expression basis."""

    def __init__(self, path):
        with np.load(path) as z:
            self.template = z["template_vertex_positions"]
            self.identity_basis, self.expression_basis = z["vertex_identity_basis"], z["expression_basis"]
            self.expression_names = [str(n) for n in z["expression_names"]]
            self.triangles = z["triangles"]
            self.groups = dict(zip((str(n) for n in z["vertex_group_names"]), z["vertex_groups"] > 0.5))
            self.triangle_uvs = self._tiled(z["triangle_uvs"])
        self.identity_dim, self.expression_dim = len(self.identity_basis), len(self.expression_basis)

    def _tiled(self, uvs):
        """Every part of the head in its own unit square."""
        uvs = uvs.copy()
        done = np.zeros(len(uvs), bool)
        for tile, names in enumerate(TILES):
            masks = [self.groups[n] for n in names]
            both = len(names) == 2 and names[1].startswith("eye_")
            inside = ((masks[0] & masks[1]) if both else np.any(masks, axis=0))[self.triangles].all(axis=1)
            uvs[inside, :, 0] += tile
            done |= inside
        if not done.all():
            raise ValueError("The GNM file has faces outside its known parts.")
        return uvs

    def __call__(self, identity=None, expression=None):
        v = self.template.astype(np.float32)
        if identity is not None:
            v = v + np.einsum("i,ivk->vk", np.asarray(identity, np.float32), self.identity_basis)
        if expression is not None:
            v = v + np.einsum("i,ivk->vk", np.asarray(expression, np.float32), self.expression_basis)
        return v


@lru_cache(maxsize=2)
def shape(folder, name=SHAPE):
    return Shape(Path(folder) / name)


def landmark_indices(folder):
    """GNM vertex of every 2D landmark."""
    meta = json.loads((Path(folder) / LANDMARKS / "metadata.json").read_text())
    return np.asarray(meta["signatures"][0]["tasks"][0]["landmarks"]["landmark_indices"])


# ---- detectors


def _square(points_or_size, grow):
    """Square region (corner, side) around points, grown about its middle."""
    if isinstance(points_or_size, tuple):
        corner, size = np.zeros(2, np.float32), np.asarray(points_or_size, float)
    else:
        corner, size = points_or_size.min(axis=0), np.ptp(points_or_size, axis=0)
    side = np.float32(size.max()) * (1.0 + grow)
    return corner + size / 2.0 - side / 2.0, side


def _iou(a, b):
    lo, hi = np.maximum(a[0], b[0]), np.minimum(a[1], b[1])
    inter = np.prod(np.maximum(hi - lo, 0))
    union = np.prod(a[1] - a[0]) + np.prod(b[1] - b[0]) - inter
    return inter / union if union > 0 else 0.0


class _Model:
    def __init__(self, folder, accelerator):
        try:
            from ai_edge_litert import compiled_model
            from ai_edge_litert.cpu_options import CpuOptions
            from ai_edge_litert.gpu_options import GpuOptions
        except ImportError as error:
            raise RuntimeError("The moving head needs the Python package ai-edge-litert (see README).") from error
        meta = json.loads((folder / "metadata.json").read_text())
        self.size = int(meta["roi_info"]["roi_size"]["width"])
        self.grow = float(meta["roi_info"]["expansion_factor"])
        self.border = {"constant": cv2.BORDER_CONSTANT, "replicate": cv2.BORDER_REPLICATE}[meta["roi_info"]["padding_mode"]]
        self.signature = meta["default_signature"]
        kind = getattr(compiled_model.HardwareAccelerator, accelerator.upper())
        # in half precision, the default on a graphics card, the regressor gives the same answer for every picture
        options = compiled_model.Options(
            hardware_accelerators=kind,
            cpu_options=CpuOptions(num_threads=min(10, max(1, (os.cpu_count() or 2) // 2))),
            gpu_options=GpuOptions(enforce_f32=True),
        )
        self.model = compiled_model.CompiledModel.from_file(str(folder / "model.tflite"), options=options)
        details = self.model.get_input_tensor_details(self.signature)
        ((self.input_name, detail),) = details.items()
        if tuple(detail["shape"]) != (1, self.size, self.size, 3):
            self.model.resize_input_tensor_by_name(self.signature, self.input_name, [1, self.size, self.size, 3], strict=True)
        self.outputs = {
            n: (tuple(int(x) for x in d["shape"]), np.dtype(d["dtype"])) for n, d in self.model.get_output_tensor_details(self.signature).items()
        }
        self.input = self.model.create_input_buffer_by_name(self.signature, self.input_name)
        self.output = {n: self.model.create_output_buffer_by_name(self.signature, n) for n in self.outputs}

    def run(self, image, region):
        corner, side = region
        scale = self.size / side
        warp = np.hstack([np.diag([scale, scale]), (-np.asarray(corner, float) * scale)[:, None]])
        source = image
        if 2 * scale < 1:
            source = cv2.resize(image, None, fx=2 * scale, fy=2 * scale, interpolation=cv2.INTER_AREA)
            warp = warp @ np.diag([1 / (2 * scale), 1 / (2 * scale), 1.0])
        crop = cv2.warpAffine(source, warp, (self.size, self.size), flags=cv2.INTER_LINEAR, borderMode=self.border)
        self.input.write(np.ascontiguousarray(crop[None]))
        self.model.run_by_name(self.signature, {self.input_name: self.input}, self.output)
        return {n: self.output[n].read(int(np.prod(s)), t).reshape(s) for n, (s, t) in self.outputs.items()}, scale


class FaceDetector:
    """2D landmarks and, when asked for, GNM parameters of the one face in a picture."""

    def __init__(self, folder, accelerator="cpu", regressor=True):
        self.landmarks = _Model(Path(folder) / LANDMARKS, accelerator)
        self.regressor = _Model(Path(folder) / REGRESSOR, accelerator) if regressor else None

    def _landmarks(self, image, region):
        out, scale = self.landmarks.run(image, region)
        xy = (out["landmarks_pixel"][0] / scale + region[0]).astype(np.float32)
        variance = out["landmarks_variances"][0]
        return xy, np.sqrt(np.maximum(variance.reshape(len(xy), -1).mean(axis=1), 0)) / scale

    def __call__(self, image, near=None):
        """image: HxWx3 uint8 RGB; near: landmarks of the same face one frame earlier, to look there first. Returns None when there is no face."""
        height, width = image.shape[:2]
        if near is not None:
            region, last = _square(near, self.landmarks.grow), (near.min(axis=0), near.max(axis=0))
        else:
            region, last = _square((width, height), 0.0), None
        for _ in range(3):
            xy, _ = self._landmarks(image, region)
            xy = xy[np.isfinite(xy).all(axis=1)]
            if len(xy) < 2:
                return None
            box = xy.min(axis=0), xy.max(axis=0)
            if (box[1] - box[0]).min() < 1 or (box[1] < 0).any() or (box[0] > (width, height)).any():
                return None
            region = _square(xy, self.landmarks.grow)
            if last is not None and _iou(last, box) >= 0.95:
                break
            last = box
        points = np.stack(box)
        xy, sigma = self._landmarks(image, _square(points, self.landmarks.grow))
        result = {"xy": xy, "sig": sigma}
        if self.regressor:
            out, _ = self.regressor.run(image, _square(points, self.regressor.grow))
            result.update(
                idn=out["identity.coefficients"][0],
                exp=out["expression.coefficients"][0],
                tr=out["translation.camera"][0],
                rot=Rotation.from_matrix(out["rotations.rotmats"][0]).as_rotvec().astype(np.float32),
            )
        return result
