"""Textured one-quad GLB used by the binding tests."""
import base64
import json
import struct

import numpy as np

PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGP4z8DwHwAFAAH/iZk9HQAAAABJRU5ErkJggg=="
)


def write_fixture_glb(path):
    positions = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
    ], dtype="<f4")
    normals = np.tile([0.0, 0.0, 1.0], (4, 1)).astype("<f4")
    uv = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype="<f4")
    colors = np.tile([255, 0, 0, 255], (4, 1)).astype("u1")
    indices = np.array([0, 1, 2, 0, 2, 3], dtype="<u2")

    binary = bytearray()
    views = []

    def add_view(data, target=None):
        while len(binary) % 4:
            binary.append(0)
        view = {"buffer": 0, "byteOffset": len(binary), "byteLength": len(data)}
        if target is not None:
            view["target"] = target
        views.append(view)
        binary.extend(data)
        return len(views) - 1

    position_view = add_view(positions.tobytes(), 34962)
    normal_view = add_view(normals.tobytes(), 34962)
    uv_view = add_view(uv.tobytes(), 34962)
    color_view = add_view(colors.tobytes(), 34962)
    index_view = add_view(indices.tobytes(), 34963)
    image_view = add_view(PNG)
    buffer_length = len(binary)

    document = {
        "asset": {"version": "2.0", "generator": "adapter-test"},
        "buffers": [{"byteLength": buffer_length}],
        "bufferViews": views,
        "accessors": [
            {"bufferView": position_view, "componentType": 5126, "count": 4, "type": "VEC3"},
            {"bufferView": normal_view, "componentType": 5126, "count": 4, "type": "VEC3"},
            {"bufferView": uv_view, "componentType": 5126, "count": 4, "type": "VEC2"},
            {"bufferView": color_view, "componentType": 5121, "normalized": True, "count": 4, "type": "VEC4"},
            {"bufferView": index_view, "componentType": 5123, "count": 6, "type": "SCALAR"},
        ],
        "images": [{"bufferView": image_view, "mimeType": "image/png", "name": "red"}],
        "samplers": [{}],
        "textures": [{"sampler": 0, "source": 0}],
        "materials": [{
            "name": "textured",
            "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "roughnessFactor": 0.7},
        }],
        "meshes": [{"primitives": [{
            "attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2, "COLOR_0": 3},
            "indices": 4,
            "material": 0,
        }]}],
        "nodes": [{"mesh": 0, "translation": [1.0, 0.5, -2.0], "scale": [2.0, 2.0, 2.0]}],
        "scenes": [{"nodes": [0]}],
        "scene": 0,
    }

    json_chunk = json.dumps(document, separators=(",", ":")).encode()
    json_chunk += b" " * (-len(json_chunk) % 4)
    binary.extend(b"\0" * (-len(binary) % 4))
    total = 12 + 8 + len(json_chunk) + 8 + len(binary)
    path.write_bytes(
        struct.pack("<4sII", b"glTF", 2, total)
        + struct.pack("<II", len(json_chunk), 0x4E4F534A)
        + json_chunk
        + struct.pack("<II", len(binary), 0x004E4942)
        + binary
    )
