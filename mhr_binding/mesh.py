from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class GeneratedTexture:
    texture_index: int
    image_index: int
    mime_type: str | None
    data: bytes
    name: str | None = None
    texture: dict[str, Any] = field(default_factory=dict)
    image: dict[str, Any] = field(default_factory=dict)


@dataclass
class GeneratedHumanMesh:
    vertices: np.ndarray
    faces: np.ndarray
    normals: np.ndarray | None
    uv: np.ndarray | None
    materials: list[dict[str, Any]]
    textures: list[GeneratedTexture]
    source_name: str
    metadata: dict[str, Any] = field(default_factory=dict)
    face_materials: np.ndarray | None = None
    vertex_colors: np.ndarray | None = None

    def __post_init__(self):
        self.vertices = np.ascontiguousarray(self.vertices, dtype=np.float32)
        self.faces = np.ascontiguousarray(self.faces, dtype=np.int64)
        self.normals = self._attribute(self.normals, 3, "normals")
        self.uv = self._attribute(self.uv, 2, "uv")
        self.vertex_colors = self._attribute(self.vertex_colors, (3, 4), "vertex_colors")

        if self.vertices.ndim != 2 or self.vertices.shape[1] != 3:
            raise ValueError(f"vertices must have shape (N, 3), got {self.vertices.shape}")
        if self.faces.ndim != 2 or self.faces.shape[1] != 3:
            raise ValueError(f"faces must have shape (F, 3), got {self.faces.shape}")
        if not self.source_name:
            raise ValueError("source_name must not be empty")
        if not np.isfinite(self.vertices).all():
            raise ValueError("vertices contain non-finite values")
        if len(self.faces) and (self.faces.min() < 0 or self.faces.max() >= len(self.vertices)):
            raise ValueError("faces contain an out-of-range vertex index")

        if self.face_materials is None:
            self.face_materials = np.full(len(self.faces), -1, dtype=np.int32)
        else:
            self.face_materials = np.ascontiguousarray(self.face_materials, dtype=np.int32)
            if self.face_materials.shape != (len(self.faces),):
                raise ValueError("face_materials must contain one entry per face")
            if len(self.face_materials) and self.face_materials.max(initial=-1) >= len(self.materials):
                raise ValueError("face_materials contains an out-of-range material index")

        self.metadata.setdefault("vertex_count", len(self.vertices))
        self.metadata.setdefault("face_count", len(self.faces))
        if len(self.vertices):
            self.metadata.setdefault("bounds", np.stack((self.vertices.min(0), self.vertices.max(0))).tolist())

    def _attribute(self, value, widths, name):
        if value is None:
            return None
        value = np.ascontiguousarray(value, dtype=np.float32)
        valid_widths = (widths,) if isinstance(widths, int) else widths
        if value.ndim != 2 or value.shape[0] != len(self.vertices) or value.shape[1] not in valid_widths:
            expected = "/".join(str(width) for width in valid_widths)
            raise ValueError(f"{name} must have shape (N, {expected})")
        if not np.isfinite(value).all():
            raise ValueError(f"{name} contains non-finite values")
        return value

    @property
    def height(self) -> float:
        if not len(self.vertices):
            return 0.0
        return float(np.ptp(self.vertices[:, 1]))
