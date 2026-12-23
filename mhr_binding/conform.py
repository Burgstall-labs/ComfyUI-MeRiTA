"""Repair the small faults that glTF validators report in a finished GLB.

Zero or non-unit normals get the direction of the faces around them, joint indices
whose weight is zero become 0, and empty top-level lists are removed. Nothing that
a viewer draws changes, except the shading at a vertex that had no usable normal.
"""
import json
import struct

import numpy as np

from .glb import _COMPONENT_DTYPES, _TYPE_WIDTHS, read_accessor, read_glb_bytes


def _rows(document, binary, index):
    """writable view of an accessor's rows inside the bytearray"""
    accessor = document["accessors"][index]
    view = document["bufferViews"][accessor["bufferView"]]
    dtype, width = np.dtype(_COMPONENT_DTYPES[accessor["componentType"]]), _TYPE_WIDTHS[accessor["type"]]
    offset = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
    return np.ndarray((accessor["count"], width), dtype, binary, offset, (view.get("byteStride", dtype.itemsize * width), dtype.itemsize))


def _face_directions(positions, faces, rows):
    """unit normal of the faces around each row; (0, 0, 1) where there are none or they cancel out"""
    faces = faces[np.isin(faces, rows).any(1)]
    corners = positions[faces].astype(np.float64)
    cross = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    total = np.zeros((len(positions), 3))
    for corner in range(3):
        np.add.at(total, faces[:, corner], cross)
    total = total[rows]
    lengths = np.linalg.norm(total, axis=1, keepdims=True)
    return np.where(lengths > 0, total / np.where(lengths > 0, lengths, 1), (0., 0., 1.))


def conform_glb(data):
    """Return (repaired GLB bytes, report); the same bytes when there is nothing to repair."""
    document, original = read_glb_bytes(data)
    binary = bytearray(original)
    report = {"normals_repaired": 0, "unused_joint_indices_cleared": 0,
              "empty_lists_removed": [key for key, value in document.items() if isinstance(value, list) and not value]}
    done = set()
    for mesh in document.get("meshes", []):
        for primitive in mesh["primitives"]:
            attributes = primitive["attributes"]
            if "NORMAL" in attributes and attributes["NORMAL"] not in done:
                done.add(attributes["NORMAL"])
                normals = _rows(document, binary, attributes["NORMAL"])
                bad = np.flatnonzero(~(np.abs(np.linalg.norm(normals, axis=1) - 1) < 5e-4))
                if len(bad):
                    positions = read_accessor(document, original, attributes["POSITION"])
                    indices = read_accessor(document, original, primitive["indices"]) if "indices" in primitive else np.arange(len(positions))
                    normals[bad] = _face_directions(positions, indices.reshape(-1, 3).astype(np.int64), bad)
                    report["normals_repaired"] += len(bad)
            for key in ("JOINTS_0", "JOINTS_1"):
                if key in attributes and attributes[key] not in done:
                    done.add(attributes[key])
                    joints = _rows(document, binary, attributes[key])
                    unused = (_rows(document, binary, attributes[key.replace("JOINTS", "WEIGHTS")]) == 0) & (joints != 0)
                    joints[unused] = 0
                    report["unused_joint_indices_cleared"] += int(unused.sum())
    if not any(report.values()):
        return data, report
    for key in report["empty_lists_removed"]:
        del document[key]
    text = json.dumps(document, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    return b"".join((struct.pack("<4sII", b"glTF", 2, 28 + len(text) + len(binary)), struct.pack("<II", len(text), 0x4E4F534A), text,
                     struct.pack("<II", len(binary), 0x004E4942), binary)), report
