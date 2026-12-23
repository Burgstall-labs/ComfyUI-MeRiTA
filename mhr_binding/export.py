import copy
import json
import struct
from pathlib import Path

import numpy as np
import trimesh

from .glb import _image_bytes, read_glb
from .mesh import GeneratedHumanMesh
from .skinning import SkinnedMeshFrame


_GEOMETRY_EXTENSIONS = {"EXT_meshopt_compression", "KHR_draco_mesh_compression"}


def _join_doubled_normals(vertices, faces, cross, normals):
    """One shading direction for vertices that are doubled at the same position (texture seams, the neck joint).

    Each side alone only knows its own faces, which shades the seam as a line. Sides that face opposite ways are two
    walls of a thin part and stay apart. Rows that are not doubled keep their value.
    """
    _, group, count = np.unique(vertices, axis=0, return_inverse=True, return_counts=True)
    group = group.reshape(-1)
    used = np.zeros(len(vertices), dtype=bool)
    used[faces] = True
    rows = np.flatnonzero(used & (count[group] > 1))
    rows = rows[np.argsort(group[rows], kind="stable")]
    # corner angles weigh the faces, so the result does not depend on how the surface is cut into triangles
    unit = cross / np.linalg.norm(cross, axis=1, keepdims=True)
    total = np.zeros_like(vertices)
    for a, b, c in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        u, v = vertices[faces[:, b]] - vertices[faces[:, a]], vertices[faces[:, c]] - vertices[faces[:, a]]
        angle = np.arctan2(np.linalg.norm(np.cross(u, v), axis=1), (u * v).sum(axis=1))
        for axis in range(3):
            total[:, axis] += np.bincount(faces[:, a], weights=unit[:, axis] * angle, minlength=len(vertices))
    joined = total.copy()
    for step in range(1, int(count.max(initial=1))):
        first, second = rows[:-step], rows[step:]
        same = (group[first] == group[second]) & ((normals[first] * normals[second]).sum(axis=1) > 0)
        joined[first[same]] += total[second[same]]
        joined[second[same]] += total[first[same]]
    length = np.linalg.norm(joined, axis=1)
    rows = rows[length[rows] > 1e-6]
    result = normals.copy()
    result[rows] = joined[rows] / length[rows, None]
    return result, len(rows)


def _complete_export_normals(vertices, faces):
    """Complete export-only NORMAL rows without changing the surface itself.

    Trimesh returns a zero (or denormal) normal for unreferenced rows and for
    exact opposing-face cancellation.  The former has no rendered surface; the
    latter is only repaired when the incident geometry proves that every face
    is collinear with one opposing direction.  Other referenced failures are
    invalid geometry, not a shading value this exporter may invent.
    """
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces)
    if (vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all()
            or faces.ndim != 2 or faces.shape[1] != 3 or not np.issubdtype(faces.dtype, np.integer)
            or np.any(faces < 0) or np.any(faces >= len(vertices))):
        raise ValueError("NORMAL completion requires finite vertices and valid triangle indices")
    triangles = vertices[faces]
    cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    lengths = np.linalg.norm(cross, axis=1)
    if not np.isfinite(lengths).all() or np.any(lengths == 0.):
        raise ValueError("NORMAL completion rejects degenerate referenced triangles")
    computed = trimesh.Trimesh(vertices=vertices, faces=faces, process=False).vertex_normals.astype(np.float64)
    if computed.shape != vertices.shape or not np.isfinite(computed).all():
        raise ValueError("NORMAL completion received invalid computed normals")
    used = np.zeros(len(vertices), dtype=bool)
    used[np.unique(faces)] = True
    result = computed.copy()
    magnitudes = np.linalg.norm(result, axis=1)
    valid = used & (magnitudes > 1e-8)
    result[valid] /= magnitudes[valid, None]
    unused = ~used
    result[unused] = (0., 0., 1.)
    repaired = []
    geometry_normalized = []
    for vertex in np.flatnonzero(used & ~valid):
        incident = np.flatnonzero(np.any(faces == vertex, axis=1))
        vectors = cross[incident]
        areas = lengths[incident]
        summed = vectors.sum(axis=0)
        relative_sum = float(np.linalg.norm(summed) / areas.sum())
        # A valid but very small triangle may have been rounded to a zero
        # Trimesh normal. Its own non-cancelling face geometry still provides
        # an unambiguous unit direction at any coordinate scale.
        if relative_sum > 1e-8:
            result[vertex] = summed / np.linalg.norm(summed)
            geometry_normalized.append(int(vertex))
            continue
        chosen = int(np.argmax(areas))
        direction = vectors[chosen] / areas[chosen]
        alignment = vectors @ direction / areas
        if (len(incident) < 2 or not np.isfinite(alignment).all()
                or np.any(np.abs(alignment) < 1. - 1e-8)
                or not np.any(alignment < 0.) or relative_sum > 1e-8):
            raise ValueError("referenced NORMAL lacks certified opposing-face cancellation")
        result[vertex] = direction
        repaired.append({"vertex": int(vertex), "incident_faces": incident.astype(int).tolist(),
                         "chosen_incident_face": int(incident[chosen]),
                         "relative_cross_sum": relative_sum,
                         "minimum_absolute_face_alignment": float(np.abs(alignment).min())})
    result, doubled = _join_doubled_normals(vertices, faces, cross, result)
    final_lengths = np.linalg.norm(result, axis=1)
    if not np.isfinite(result).all() or not np.allclose(final_lengths, 1., atol=1e-6, rtol=0.):
        raise ValueError("NORMAL completion failed to produce unit vectors")
    return result.astype(np.float32), {
        "policy": "normalize computed referenced normals; canonicalize unused rows; certify opposing-face cancellation only; join doubled rows",
        "referenced_vertices": int(used.sum()), "unused_vertices": int(unused.sum()),
        "unused_rows_canonicalized": int(unused.sum()),
        "small_scale_geometry_rows_normalized": geometry_normalized,
        "cancellation_rows_repaired": repaired,
        "doubled_rows_joined": doubled,
        "positions_uv_faces_skin_unchanged": True,
    }


def _zero_exact_zero_weight_joints(joints, weights):
    """Canonicalize irrelevant joint slots without changing LBS deformation."""
    joints = np.asarray(joints)
    weights = np.asarray(weights)
    if joints.shape != weights.shape or joints.ndim != 2 or joints.shape[1] not in (4, 8):
        raise ValueError("joint cleanup requires matching four- or eight-influence rows")
    result = joints.copy()
    zero = weights == 0.
    changed = zero & (result != 0)
    result[zero] = 0
    return result, int(changed.sum())


def _write_glb(path, document, binary):
    binary = bytes(binary)
    document["buffers"] = [{"byteLength": len(binary)}]
    json_chunk = json.dumps(document, separators=(",", ":")).encode()
    json_chunk += b" " * (-len(json_chunk) % 4)
    binary += b"\0" * (-len(binary) % 4)
    total = 12 + 8 + len(json_chunk) + 8 + len(binary)
    payload = (
        struct.pack("<4sII", b"glTF", 2, total)
        + struct.pack("<II", len(json_chunk), 0x4E4F534A)
        + json_chunk
        + struct.pack("<II", len(binary), 0x004E4942)
        + binary
    )
    Path(path).write_bytes(payload)


def _texture_index_remap(value, texture_map, parent_key=None):
    if isinstance(value, list):
        return [_texture_index_remap(item, texture_map, parent_key) for item in value]
    if not isinstance(value, dict):
        return value
    result = {}
    for key, item in value.items():
        if key == "index" and parent_key is not None and "texture" in parent_key.lower():
            result[key] = texture_map[item]
        else:
            result[key] = _texture_index_remap(item, texture_map, key)
    return result


def _remove_or_retarget_morph_animation(document, mesh_node, debug_node=None):
    kept_animations = []
    for animation_index, animation in enumerate(document.get("animations", [])):
        if not isinstance(animation, dict):
            raise ValueError(f"animation {animation_index} must be an object")
        channels = animation.get("channels", [])
        samplers = animation.get("samplers", [])
        if not isinstance(channels, list) or not isinstance(samplers, list):
            raise ValueError(f"animation {animation_index} channels and samplers must be arrays")
        if not channels:
            if samplers:
                raise ValueError(f"animation {animation_index} has samplers but no channels")
            # glTF does not allow an empty animation object.  A source clip
            # with no channels has no observable motion to retain.
            continue
        kept_channels = []
        used_samplers = []
        for channel_index, channel in enumerate(channels):
            if not isinstance(channel, dict) or not isinstance(channel.get("sampler"), int):
                raise ValueError(f"animation {animation_index} channel {channel_index} has no integer sampler")
            sampler_index = channel["sampler"]
            if sampler_index < 0 or sampler_index >= len(samplers):
                raise ValueError(f"animation {animation_index} channel {channel_index} references a missing sampler")
            if not isinstance(samplers[sampler_index], dict):
                raise ValueError(f"animation {animation_index} sampler {sampler_index} must be an object")
            target = channel.get("target", {})
            if not isinstance(target, dict):
                raise ValueError(f"animation {animation_index} channel {channel_index} has an invalid target")
            if target.get("node") == mesh_node and target.get("path") == "weights":
                if debug_node is None:
                    continue
                channel = copy.deepcopy(channel)
                channel["target"]["node"] = debug_node
            kept_channels.append(channel)
            used_samplers.append(channel["sampler"])
        # Removing the only morph channels produces no animation.  Omit the
        # animation object entirely instead of emitting glTF's invalid empty
        # `channels`/`samplers` arrays.
        if not kept_channels:
            continue
        sampler_map = {old: new for new, old in enumerate(dict.fromkeys(used_samplers))}
        animation["samplers"] = [samplers[old] for old in sampler_map]
        for channel in kept_channels:
            channel["sampler"] = sampler_map[channel["sampler"]]
        animation["channels"] = kept_channels
        kept_animations.append(animation)
    if kept_animations:
        document["animations"] = kept_animations
    else:
        document.pop("animations", None)


def _find_parent(document, child):
    for index, node in enumerate(document.get("nodes", [])):
        if child in node.get("children", []):
            return index
    return None


def _normalize_node_rotations(document):
    """Normalize static node quaternions emitted by the upstream MHR writer.

    Its float32 rounding can serialize a nominal unit component as
    1.000000119, which the Khronos validator correctly rejects.
    """
    for index, node in enumerate(document.get("nodes", [])):
        if "rotation" not in node:
            continue
        rotation = np.asarray(node["rotation"], dtype=np.float64)
        if rotation.shape != (4,) or not np.isfinite(rotation).all():
            raise ValueError(f"glTF node {index} has an invalid rotation quaternion")
        norm = float(np.linalg.norm(rotation))
        if not np.isfinite(norm) or norm <= 1e-12:
            raise ValueError(f"glTF node {index} has a zero rotation quaternion")
        rotation /= norm
        rotation /= np.linalg.norm(rotation)
        node["rotation"] = rotation.tolist()


def _identity_node_transform(node):
    if "matrix" in node:
        matrix = np.asarray(node["matrix"], dtype=np.float64)
        return (matrix.shape == (16,) and np.isfinite(matrix).all()
                and np.allclose(matrix, np.eye(4).reshape(-1, order="F"), atol=1e-12, rtol=0))
    translation = np.asarray(node.get("translation", (0, 0, 0)), dtype=np.float64)
    rotation = np.asarray(node.get("rotation", (0, 0, 0, 1)), dtype=np.float64)
    scale = np.asarray(node.get("scale", (1, 1, 1)), dtype=np.float64)
    return (translation.shape == (3,) and rotation.shape == (4,) and scale.shape == (3,)
            and np.isfinite(translation).all() and np.isfinite(rotation).all() and np.isfinite(scale).all()
            and np.allclose(translation, 0, atol=1e-12, rtol=0)
            and np.allclose(rotation, (0, 0, 0, 1), atol=1e-12, rtol=0)
            and np.allclose(scale, 1, atol=1e-12, rtol=0))


def _detach_skinned_meshes_from_identity_wrapper(document):
    """Remove an empty identity wrapper from around any skinned mesh nodes.

    The MHR writer places both its joint hierarchy and mesh under an identity
    ``track00`` node. Skinned mesh nodes are expected to be scene roots by
    glTF consumers; detaching only when the wrapper is identity preserves the
    mesh and joint world transforms exactly.
    """
    nodes = document.get("nodes", [])
    joint_nodes = {int(joint) for skin in document.get("skins", []) for joint in skin.get("joints", [])}
    scenes = document.get("scenes", [])
    if not scenes:
        return
    for mesh_index, node in enumerate(nodes):
        if "skin" not in node:
            continue
        parent_index = _find_parent(document, mesh_index)
        if parent_index is None or parent_index in joint_nodes:
            continue
        parent = nodes[parent_index]
        if not _identity_node_transform(parent):
            continue
        reachable_scenes = []
        for scene in scenes:
            reachable = set()
            stack = list(scene.get("nodes", []))
            while stack:
                current = stack.pop()
                if current in reachable:
                    continue
                reachable.add(current)
                stack.extend(nodes[current].get("children", []))
            if mesh_index in reachable:
                reachable_scenes.append(scene)
        if not reachable_scenes:
            continue
        parent["children"] = [child for child in parent.get("children", []) if child != mesh_index]
        for scene in reachable_scenes:
            roots = scene.setdefault("nodes", [])
            if mesh_index not in roots:
                roots.append(mesh_index)


def _primitive_ranges(mesh):
    ranges = mesh.metadata.get("primitive_ranges")
    if ranges:
        return ranges
    material = int(mesh.face_materials[0]) if len(mesh.face_materials) and np.all(mesh.face_materials == mesh.face_materials[0]) else -1
    if len(mesh.face_materials) and not np.all(mesh.face_materials == material):
        raise ValueError("mesh has multiple face materials but no primitive ranges")
    return [{
        "vertex_start": 0,
        "vertex_count": len(mesh.vertices),
        "face_start": 0,
        "face_count": len(mesh.faces),
        "material": material,
    }]


def build_animated_glb(
    output_path: str | Path,
    mesh: GeneratedHumanMesh,
    rest_vertices,
    joint_indices,
    weights,
    animated_mhr: SkinnedMeshFrame,
    *,
    keep_mhr_debug=False,
    double_sided_materials=False,
):
    rest_vertices = np.asarray(rest_vertices, dtype=np.float32)
    joint_indices = np.asarray(joint_indices, dtype=np.int64)
    weights = np.asarray(weights, dtype=np.float32)
    if rest_vertices.shape != mesh.vertices.shape:
        raise ValueError("rest vertex array does not match generated mesh vertices")
    if joint_indices.shape != weights.shape or joint_indices.shape[0] != len(mesh.vertices):
        raise ValueError("skin arrays do not match generated mesh vertices")
    if joint_indices.shape[1] > 8:
        raise ValueError("glTF prototype supports at most eight influences")
    if joint_indices.max(initial=0) >= len(animated_mhr.joint_nodes):
        raise ValueError("transferred joint index exceeds the animated MHR skin")
    totals = weights.sum(axis=1)
    if not np.allclose(totals, 1.0, atol=1e-5):
        raise ValueError("transferred weights do not sum to one")

    source_path = mesh.metadata.get("source_glb")
    if source_path is None:
        raise ValueError("generated mesh metadata does not contain source_glb")
    source_document, source_binary = read_glb(source_path)
    document = copy.deepcopy(animated_mhr.document)
    _normalize_node_rotations(document)
    binary = bytearray(animated_mhr.binary)
    document.setdefault("bufferViews", [])
    document.setdefault("accessors", [])

    def add_view(data, target=None):
        while len(binary) % 4:
            binary.append(0)
        view = {"buffer": 0, "byteOffset": len(binary), "byteLength": len(data)}
        if target is not None:
            view["target"] = target
        document["bufferViews"].append(view)
        binary.extend(data)
        return len(document["bufferViews"]) - 1

    def add_accessor(array, component_type, value_type, target=None, bounds=False):
        array = np.ascontiguousarray(array)
        view = add_view(array.tobytes(), target)
        accessor = {
            "bufferView": view,
            "byteOffset": 0,
            "componentType": component_type,
            "count": len(array),
            "type": value_type,
        }
        if bounds:
            accessor["min"] = array.min(axis=0).astype(float).tolist()
            accessor["max"] = array.max(axis=0).astype(float).tolist()
        document["accessors"].append(accessor)
        return len(document["accessors"]) - 1

    sampler_offset = len(document.get("samplers", []))
    document.setdefault("samplers", []).extend(copy.deepcopy(source_document.get("samplers", [])))
    image_map = {}
    document.setdefault("images", [])
    processed_images = {}
    for texture in mesh.textures:
        processed_images.setdefault(texture.image_index, texture)
    for image_index, image in enumerate(source_document.get("images", [])):
        image_data, mime_type = _image_bytes(Path(source_path), source_document, source_binary, image)
        if image_index in processed_images:
            image_data = processed_images[image_index].data
            mime_type = processed_images[image_index].mime_type
        copied = {key: copy.deepcopy(value) for key, value in image.items() if key not in {"bufferView", "uri"}}
        copied["bufferView"] = add_view(image_data)
        if mime_type is not None:
            copied["mimeType"] = mime_type
        image_map[image_index] = len(document["images"])
        document["images"].append(copied)

    texture_map = {}
    document.setdefault("textures", [])
    for texture_index, texture in enumerate(source_document.get("textures", [])):
        copied = copy.deepcopy(texture)
        if "source" in copied:
            copied["source"] = image_map[copied["source"]]
        basis = copied.get("extensions", {}).get("KHR_texture_basisu")
        if basis is not None:
            basis["source"] = image_map[basis["source"]]
        if "sampler" in copied:
            copied["sampler"] += sampler_offset
        texture_map[texture_index] = len(document["textures"])
        document["textures"].append(copied)

    material_offset = len(document.get("materials", []))
    copied_materials = [
        _texture_index_remap(material, texture_map)
        for material in source_document.get("materials", [])
    ]
    if double_sided_materials:
        for material in copied_materials:
            material["doubleSided"] = True
    document.setdefault("materials", []).extend(copied_materials)

    old_mesh = copy.deepcopy(document["meshes"][animated_mhr.mesh_index])
    old_mesh_node = copy.deepcopy(document["nodes"][animated_mhr.mesh_node])
    debug_node = None
    if keep_mhr_debug:
        debug_mesh = len(document["meshes"])
        document["meshes"].append(old_mesh)
        debug_node = len(document["nodes"])
        old_mesh_node["mesh"] = debug_mesh
        old_mesh_node["name"] = "DEBUG_MHR_BODY_HIDDEN"
        old_mesh_node["scale"] = [0.0, 0.0, 0.0]
        old_mesh_node["extras"] = {"mhr_debug": True, "visible": False}
        document["nodes"].append(old_mesh_node)
        parent = _find_parent(document, animated_mhr.mesh_node)
        if parent is not None:
            document["nodes"][parent].setdefault("children", []).append(debug_node)

    _remove_or_retarget_morph_animation(document, animated_mhr.mesh_node, debug_node)

    normals, normal_report = _complete_export_normals(rest_vertices, mesh.faces)
    ranges = _primitive_ranges(mesh)
    primitives = []
    zero_weight_joint_slots = 0
    for primitive_range in ranges:
        vertex_start = primitive_range["vertex_start"]
        vertex_count = primitive_range["vertex_count"]
        face_start = primitive_range["face_start"]
        face_count = primitive_range["face_count"]
        vertex_slice = slice(vertex_start, vertex_start + vertex_count)
        local_faces = mesh.faces[face_start:face_start + face_count] - vertex_start
        if len(local_faces) and (local_faces.min() < 0 or local_faces.max() >= vertex_count):
            raise ValueError("primitive range contains indices outside its vertex range")

        first_joints = np.pad(joint_indices[vertex_slice, :4], ((0, 0), (0, max(0, 4 - joint_indices.shape[1]))))
        first_weights = np.pad(weights[vertex_slice, :4], ((0, 0), (0, max(0, 4 - weights.shape[1]))))
        first_joints, changed = _zero_exact_zero_weight_joints(first_joints, first_weights)
        zero_weight_joint_slots += changed
        attributes = {
            "POSITION": add_accessor(rest_vertices[vertex_slice].astype("<f4"), 5126, "VEC3", 34962, bounds=True),
            "NORMAL": add_accessor(normals[vertex_slice].astype("<f4"), 5126, "VEC3", 34962),
            "JOINTS_0": add_accessor(first_joints.astype("u1"), 5121, "VEC4", 34962),
            "WEIGHTS_0": add_accessor(first_weights.astype("<f4"), 5126, "VEC4", 34962),
        }
        if mesh.uv is not None:
            attributes["TEXCOORD_0"] = add_accessor(mesh.uv[vertex_slice].astype("<f4"), 5126, "VEC2", 34962)
        if mesh.vertex_colors is not None:
            color_type = "VEC3" if mesh.vertex_colors.shape[1] == 3 else "VEC4"
            attributes["COLOR_0"] = add_accessor(mesh.vertex_colors[vertex_slice].astype("<f4"), 5126, color_type, 34962)
        if joint_indices.shape[1] > 4 and np.any(weights[vertex_slice, 4:] > 0):
            second_joints = np.pad(joint_indices[vertex_slice, 4:8], ((0, 0), (0, 8 - joint_indices.shape[1])))
            second_weights = np.pad(weights[vertex_slice, 4:8], ((0, 0), (0, 8 - weights.shape[1])))
            second_joints, changed = _zero_exact_zero_weight_joints(second_joints, second_weights)
            zero_weight_joint_slots += changed
            attributes["JOINTS_1"] = add_accessor(second_joints.astype("u1"), 5121, "VEC4", 34962)
            attributes["WEIGHTS_1"] = add_accessor(second_weights.astype("<f4"), 5126, "VEC4", 34962)

        primitive = {
            "attributes": attributes,
            "indices": add_accessor(local_faces.astype("<u4").reshape(-1), 5125, "SCALAR", 34963),
            "mode": 4,
        }
        material = primitive_range.get("material", -1)
        if material >= 0:
            primitive["material"] = material_offset + material
        primitives.append(primitive)

    document["meshes"][animated_mhr.mesh_index] = {
        "name": f"{mesh.source_name}_bound_to_mhr",
        "primitives": primitives,
        "extras": {"source_name": mesh.source_name,
                   "merita_export_normal_completion": normal_report,
                   "merita_export_zero_weight_joint_cleanup": {
                       "slots_zeroed": int(zero_weight_joint_slots),
                       "policy": "only joint components whose paired weight is exactly zero; LBS deformation unchanged",
                   }},
    }
    document["nodes"][animated_mhr.mesh_node]["name"] = f"{mesh.source_name}_mesh"
    document["nodes"][animated_mhr.mesh_node].pop("weights", None)
    document["asset"] = copy.deepcopy(document.get("asset", {"version": "2.0"}))
    document["asset"]["generator"] = "ComfyUI-MeRiTA"

    for key in ("extensionsUsed", "extensionsRequired"):
        extensions = set(document.get(key, []))
        extensions.update(value for value in source_document.get(key, []) if value not in _GEOMETRY_EXTENSIONS)
        if extensions:
            document[key] = sorted(extensions)
        else:
            document.pop(key, None)

    _detach_skinned_meshes_from_identity_wrapper(document)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    _write_glb(output_path, document, binary)
    return output_path


def _append_view(document, binary, data, target=None):
    while len(binary) % 4:
        binary.append(0)
    view = {"buffer": 0, "byteOffset": len(binary), "byteLength": len(data)}
    if target is not None:
        view["target"] = target
    document.setdefault("bufferViews", []).append(view)
    binary.extend(data)
    return len(document["bufferViews"]) - 1


def _append_accessor(document, binary, array, component_type, value_type, target=None, bounds=False):
    array = np.ascontiguousarray(array)
    accessor = {
        "bufferView": _append_view(document, binary, array.tobytes(), target),
        "byteOffset": 0,
        "componentType": component_type,
        "count": len(array),
        "type": value_type,
    }
    if bounds and len(array):
        accessor["min"] = array.min(axis=0).astype(float).tolist()
        accessor["max"] = array.max(axis=0).astype(float).tolist()
    document.setdefault("accessors", []).append(accessor)
    return len(document["accessors"]) - 1
