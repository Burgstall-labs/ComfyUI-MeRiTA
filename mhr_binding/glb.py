import base64
import copy
import json
import mimetypes
import struct
from pathlib import Path

import numpy as np

from .mesh import GeneratedHumanMesh, GeneratedTexture


_COMPONENT_DTYPES = {
    5120: np.dtype("<i1"),
    5121: np.dtype("<u1"),
    5122: np.dtype("<i2"),
    5123: np.dtype("<u2"),
    5125: np.dtype("<u4"),
    5126: np.dtype("<f4"),
}
_TYPE_WIDTHS = {
    "SCALAR": 1,
    "VEC2": 2,
    "VEC3": 3,
    "VEC4": 4,
    "MAT2": 4,
    "MAT3": 9,
    "MAT4": 16,
}


def read_glb(path: str | Path) -> tuple[dict, bytes]:
    path = Path(path)
    if path.suffix.lower() != ".glb":
        raise ValueError(f"expected a .glb file, got {path}")

    return read_glb_bytes(path.read_bytes(), source=path)


def read_glb_bytes(payload: bytes, *, source="memory.glb") -> tuple[dict, bytes]:
    """Parse exactly the immutable bytes used by a caller fingerprint."""
    path = source
    if len(payload) < 12:
        raise ValueError(f"{path} is too short to be a GLB")
    magic, version, declared_length = struct.unpack_from("<4sII", payload)
    if magic != b"glTF" or version != 2 or declared_length != len(payload):
        raise ValueError(f"{path} has an invalid GLB header")

    document = None
    binary = b""
    cursor = 12
    while cursor < len(payload):
        chunk_length, chunk_type = struct.unpack_from("<II", payload, cursor)
        cursor += 8
        chunk = payload[cursor:cursor + chunk_length]
        cursor += chunk_length
        if len(chunk) != chunk_length:
            raise ValueError(f"{path} has a truncated GLB chunk")
        if chunk_type == 0x4E4F534A:
            document = json.loads(chunk.rstrip(b" \t\r\n\0"))
        elif chunk_type == 0x004E4942:
            binary = chunk

    if document is None:
        raise ValueError(f"{path} does not contain a JSON chunk")
    return document, binary


def read_accessor(document: dict, binary: bytes, accessor_index: int) -> np.ndarray:
    accessor = document["accessors"][accessor_index]
    if "sparse" in accessor:
        raise ValueError("sparse glTF accessors are not supported by the prototype")
    if "bufferView" not in accessor:
        raise ValueError("accessors without a bufferView are not supported by the prototype")

    view = document["bufferViews"][accessor["bufferView"]]
    if view.get("buffer", 0) != 0:
        raise ValueError("GLB accessor references a non-binary-chunk buffer")
    dtype = _COMPONENT_DTYPES[accessor["componentType"]]
    width = _TYPE_WIDTHS[accessor["type"]]
    count = accessor["count"]
    offset = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
    packed_stride = dtype.itemsize * width
    stride = view.get("byteStride", packed_stride)
    if stride < packed_stride:
        raise ValueError("glTF byteStride is smaller than the accessor element")

    if stride == packed_stride:
        array = np.frombuffer(binary, dtype=dtype, count=count * width, offset=offset).reshape(count, width)
    else:
        array = np.ndarray((count, width), dtype=dtype, buffer=binary, offset=offset, strides=(stride, dtype.itemsize))
    array = array.copy()

    if accessor.get("normalized") and dtype.kind in "iu":
        array = _normalize_integer_attribute(array)
    return array[:, 0] if accessor["type"] == "SCALAR" else array


def _normalize_integer_attribute(array: np.ndarray) -> np.ndarray:
    info = np.iinfo(array.dtype)
    array = array.astype(np.float32)
    if info.min == 0:
        return array / info.max
    return np.maximum(array / info.max, -1.0)


def _node_matrix(node: dict) -> np.ndarray:
    if "matrix" in node:
        return np.asarray(node["matrix"], dtype=np.float64).reshape(4, 4, order="F")

    translation = np.asarray(node.get("translation", (0.0, 0.0, 0.0)), dtype=np.float64)
    rotation = np.asarray(node.get("rotation", (0.0, 0.0, 0.0, 1.0)), dtype=np.float64)
    scale = np.asarray(node.get("scale", (1.0, 1.0, 1.0)), dtype=np.float64)
    length = np.linalg.norm(rotation)
    if length == 0:
        raise ValueError("glTF node contains a zero quaternion")
    x, y, z, w = rotation / length
    rotation_matrix = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] = rotation_matrix @ np.diag(scale)
    matrix[:3, 3] = translation
    return matrix


def _scene_node_matrices(document: dict) -> dict[int, np.ndarray]:
    nodes = document.get("nodes", [])
    if document.get("scenes"):
        scene_index = document.get("scene", 0)
        roots = document["scenes"][scene_index].get("nodes", [])
    else:
        children = {child for node in nodes for child in node.get("children", [])}
        roots = [index for index in range(len(nodes)) if index not in children]

    result = {}

    def visit(index, parent):
        world = parent @ _node_matrix(nodes[index])
        result[index] = world
        for child in nodes[index].get("children", []):
            visit(child, world)

    for root in roots:
        visit(root, np.eye(4, dtype=np.float64))
    return result


def _image_bytes(path: Path, document: dict, binary: bytes, image: dict) -> tuple[bytes, str | None]:
    if "bufferView" in image:
        view = document["bufferViews"][image["bufferView"]]
        start = view.get("byteOffset", 0)
        end = start + view["byteLength"]
        return binary[start:end], image.get("mimeType")

    uri = image.get("uri")
    if uri is None:
        return b"", image.get("mimeType")
    if uri.startswith("data:"):
        header, encoded = uri.split(",", 1)
        mime_type = header[5:].split(";", 1)[0] or image.get("mimeType")
        data = base64.b64decode(encoded) if ";base64" in header else encoded.encode()
        return data, mime_type

    image_path = path.parent / uri
    return image_path.read_bytes(), image.get("mimeType") or mimetypes.guess_type(image_path.name)[0]


def _textures(path: Path, document: dict, binary: bytes) -> list[GeneratedTexture]:
    result = []
    images = document.get("images", [])
    for texture_index, texture in enumerate(document.get("textures", [])):
        image_index = texture.get("source")
        if image_index is None:
            image_index = texture.get("extensions", {}).get("KHR_texture_basisu", {}).get("source")
        if image_index is None:
            continue
        image = images[image_index]
        data, mime_type = _image_bytes(path, document, binary, image)
        result.append(GeneratedTexture(
            texture_index=texture_index,
            image_index=image_index,
            mime_type=mime_type,
            data=data,
            name=texture.get("name") or image.get("name"),
            texture=copy.deepcopy(texture),
            image=copy.deepcopy(image),
        ))
    return result


def load_generated_glb(path: str | Path, source_name: str, metadata: dict | None = None) -> GeneratedHumanMesh:
    path = Path(path)
    document, binary = read_glb(path)
    node_matrices = _scene_node_matrices(document)
    vertices = []
    faces = []
    normals = []
    uvs = []
    colors = []
    face_materials = []
    primitive_ranges = []

    for node_index, world in node_matrices.items():
        node = document["nodes"][node_index]
        if "mesh" not in node:
            continue
        mesh_index = node["mesh"]
        for primitive_index, primitive in enumerate(document["meshes"][mesh_index].get("primitives", [])):
            if primitive.get("mode", 4) != 4:
                raise ValueError("only triangle-list glTF primitives are supported")
            attributes = primitive.get("attributes", {})
            if "POSITION" not in attributes:
                raise ValueError("mesh primitive does not contain POSITION")

            local_vertices = read_accessor(document, binary, attributes["POSITION"]).astype(np.float64)
            homogeneous = np.concatenate((local_vertices, np.ones((len(local_vertices), 1))), axis=1)
            world_vertices = (world @ homogeneous.T).T[:, :3]
            vertex_offset = sum(len(part) for part in vertices)
            face_offset = sum(len(part) for part in faces)

            if "indices" in primitive:
                local_faces = read_accessor(document, binary, primitive["indices"]).astype(np.int64)
            else:
                local_faces = np.arange(len(local_vertices), dtype=np.int64)
            if len(local_faces) % 3:
                raise ValueError("triangle-list index count is not divisible by three")
            local_faces = local_faces.reshape(-1, 3)

            local_normals = None
            if "NORMAL" in attributes:
                local_normals = read_accessor(document, binary, attributes["NORMAL"]).astype(np.float64)
                normal_matrix = np.linalg.inv(world[:3, :3]).T
                local_normals = (normal_matrix @ local_normals.T).T
                lengths = np.linalg.norm(local_normals, axis=1, keepdims=True)
                local_normals = np.divide(local_normals, lengths, out=np.zeros_like(local_normals), where=lengths > 0)

            local_uv = read_accessor(document, binary, attributes["TEXCOORD_0"]) if "TEXCOORD_0" in attributes else None
            local_colors = read_accessor(document, binary, attributes["COLOR_0"]) if "COLOR_0" in attributes else None
            material_index = primitive.get("material", -1)

            vertices.append(world_vertices)
            faces.append(local_faces + vertex_offset)
            normals.append(local_normals)
            uvs.append(local_uv)
            colors.append(local_colors)
            face_materials.append(np.full(len(local_faces), material_index, dtype=np.int32))
            primitive_ranges.append({
                "node": node_index,
                "mesh": mesh_index,
                "primitive": primitive_index,
                "vertex_start": vertex_offset,
                "vertex_count": len(local_vertices),
                "face_start": face_offset,
                "face_count": len(local_faces),
                "material": material_index,
            })

    if not vertices:
        raise ValueError(f"{path} does not contain a scene mesh")

    adapter_metadata = dict(metadata or {})
    adapter_metadata.update({
        "source_glb": str(path.resolve()),
        "gltf_asset": copy.deepcopy(document.get("asset", {})),
        "extensions_used": list(document.get("extensionsUsed", [])),
        "extensions_required": list(document.get("extensionsRequired", [])),
        "samplers": copy.deepcopy(document.get("samplers", [])),
        "texture_definitions": copy.deepcopy(document.get("textures", [])),
        "primitive_ranges": primitive_ranges,
        "node_world_matrices": {str(index): matrix.tolist() for index, matrix in node_matrices.items()},
    })

    return GeneratedHumanMesh(
        vertices=np.concatenate(vertices),
        faces=np.concatenate(faces),
        normals=np.concatenate(normals) if all(value is not None for value in normals) else None,
        uv=np.concatenate(uvs) if all(value is not None for value in uvs) else None,
        materials=copy.deepcopy(document.get("materials", [])),
        textures=_textures(path, document, binary),
        source_name=source_name,
        metadata=adapter_metadata,
        face_materials=np.concatenate(face_materials),
        vertex_colors=np.concatenate(colors) if all(value is not None for value in colors) else None,
    )
