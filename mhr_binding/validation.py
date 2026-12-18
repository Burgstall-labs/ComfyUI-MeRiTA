import hashlib
import io
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image, UnidentifiedImageError

from .glb import _image_bytes, read_accessor, read_glb


def _texture_indices(value, parent_key=None):
    result = []
    if isinstance(value, list):
        for item in value:
            result.extend(_texture_indices(item, parent_key))
    elif isinstance(value, dict):
        for key, item in value.items():
            if key == "index" and parent_key is not None and "texture" in parent_key.lower():
                result.append(item)
            else:
                result.extend(_texture_indices(item, key))
    return result


def _image_hashes(path, document, binary):
    return {
        hashlib.sha256(_image_bytes(Path(path), document, binary, image)[0]).hexdigest()
        for image in document.get("images", [])
    }


def validate_bound_glb(path):
    path = Path(path)
    document, binary = read_glb(path)
    errors = []
    warnings = []
    max_weight_sum_error = 0.0
    uv_count = 0
    primitive_count = 0

    for node_index, node in enumerate(document.get("nodes", [])):
        if node.get("mesh", -1) >= len(document.get("meshes", [])):
            errors.append(f"node {node_index} targets an invalid mesh")
        if node.get("skin", -1) >= len(document.get("skins", [])):
            errors.append(f"node {node_index} targets an invalid skin")

    for skin_index, skin in enumerate(document.get("skins", [])):
        joint_count = len(skin.get("joints", []))
        if any(joint < 0 or joint >= len(document.get("nodes", [])) for joint in skin.get("joints", [])):
            errors.append(f"skin {skin_index} contains an invalid joint node")
        if "inverseBindMatrices" not in skin:
            errors.append(f"skin {skin_index} has no inverse bind matrices")
        else:
            matrices = read_accessor(document, binary, skin["inverseBindMatrices"])
            if matrices.shape != (joint_count, 16):
                errors.append(f"skin {skin_index} inverse bind matrix count does not match its joints")

    mesh_skins = {}
    for node in document.get("nodes", []):
        if "mesh" in node and "skin" in node:
            mesh_skins.setdefault(node["mesh"], set()).add(node["skin"])

    for mesh_index, mesh in enumerate(document.get("meshes", [])):
        for primitive_index, primitive in enumerate(mesh.get("primitives", [])):
            primitive_count += 1
            attributes = primitive.get("attributes", {})
            if "POSITION" not in attributes:
                errors.append(f"mesh {mesh_index} primitive {primitive_index} has no POSITION")
                continue
            positions = read_accessor(document, binary, attributes["POSITION"])
            vertex_count = len(positions)
            for name, accessor_index in attributes.items():
                values = read_accessor(document, binary, accessor_index)
                if len(values) != vertex_count:
                    errors.append(f"mesh {mesh_index} primitive {primitive_index} {name} count differs from POSITION")
            if "TEXCOORD_0" in attributes:
                uv_count += vertex_count
            if "indices" in primitive:
                indices = read_accessor(document, binary, primitive["indices"])
                if len(indices) and (indices.min() < 0 or indices.max() >= vertex_count):
                    errors.append(f"mesh {mesh_index} primitive {primitive_index} contains an invalid vertex index")
            material = primitive.get("material")
            if material is not None and not 0 <= material < len(document.get("materials", [])):
                errors.append(f"mesh {mesh_index} primitive {primitive_index} targets an invalid material")

            if mesh_index in mesh_skins:
                for required in ("JOINTS_0", "WEIGHTS_0"):
                    if required not in attributes:
                        errors.append(f"skinned mesh {mesh_index} primitive {primitive_index} has no {required}")
                if "JOINTS_0" not in attributes or "WEIGHTS_0" not in attributes:
                    continue
                joints = read_accessor(document, binary, attributes["JOINTS_0"]).astype(np.int64)
                weights = read_accessor(document, binary, attributes["WEIGHTS_0"]).astype(np.float64)
                if "JOINTS_1" in attributes or "WEIGHTS_1" in attributes:
                    if "JOINTS_1" not in attributes or "WEIGHTS_1" not in attributes:
                        errors.append(f"skinned mesh {mesh_index} primitive {primitive_index} has an incomplete second weight set")
                    else:
                        joints = np.concatenate((joints, read_accessor(document, binary, attributes["JOINTS_1"])), axis=1)
                        weights = np.concatenate((weights, read_accessor(document, binary, attributes["WEIGHTS_1"])), axis=1)
                for skin_index in mesh_skins[mesh_index]:
                    if len(joints) and joints.max() >= len(document["skins"][skin_index]["joints"]):
                        errors.append(f"skinned mesh {mesh_index} primitive {primitive_index} has an out-of-range joint")
                weight_error = np.abs(weights.sum(axis=1) - 1.0)
                max_weight_sum_error = max(max_weight_sum_error, float(weight_error.max(initial=0.0)))
                if np.any(weight_error > 1e-4):
                    errors.append(f"skinned mesh {mesh_index} primitive {primitive_index} weights do not sum to one")

    for material_index, material in enumerate(document.get("materials", [])):
        if any(index < 0 or index >= len(document.get("textures", [])) for index in _texture_indices(material)):
            errors.append(f"material {material_index} targets an invalid texture")
    for texture_index, texture in enumerate(document.get("textures", [])):
        source = texture.get("source")
        if source is None:
            source = texture.get("extensions", {}).get("KHR_texture_basisu", {}).get("source")
        if source is None or not 0 <= source < len(document.get("images", [])):
            errors.append(f"texture {texture_index} targets an invalid image")
    for image_index, image in enumerate(document.get("images", [])):
        data, mime_type = _image_bytes(path, document, binary, image)
        if not data:
            errors.append(f"image {image_index} is empty")
        elif mime_type in {"image/png", "image/jpeg", "image/webp"}:
            try:
                with Image.open(io.BytesIO(data)) as decoded:
                    decoded.verify()
            except (OSError, UnidentifiedImageError) as error:
                errors.append(f"image {image_index} cannot be decoded: {error}")

    for animation_index, animation in enumerate(document.get("animations", [])):
        for channel in animation.get("channels", []):
            if channel.get("sampler", -1) >= len(animation.get("samplers", [])):
                errors.append(f"animation {animation_index} channel targets an invalid sampler")
            target = channel.get("target", {})
            if target.get("node", -1) >= len(document.get("nodes", [])):
                errors.append(f"animation {animation_index} channel targets an invalid node")
            if target.get("path") == "weights" and "node" in target:
                node = document["nodes"][target["node"]]
                mesh = document["meshes"][node["mesh"]] if "mesh" in node else None
                if mesh is None or not any(primitive.get("targets") for primitive in mesh.get("primitives", [])):
                    errors.append(f"animation {animation_index} has weights targeting a mesh without morph targets")

    try:
        scene = trimesh.load(path, force="scene", process=False)
        reload_geometry_count = len(scene.geometry)
    except Exception as error:
        errors.append(f"trimesh reload failed: {error}")
        reload_geometry_count = 0

    if not document.get("animations"):
        warnings.append("GLB has no animations")
    return {
        "valid": not errors,
        "errors": errors,
        "warnings": warnings,
        "node_count": len(document.get("nodes", [])),
        "skin_count": len(document.get("skins", [])),
        "animation_count": len(document.get("animations", [])),
        "primitive_count": primitive_count,
        "material_count": len(document.get("materials", [])),
        "texture_count": len(document.get("textures", [])),
        "image_count": len(document.get("images", [])),
        "uv_count": uv_count,
        "max_weight_sum_error": max_weight_sum_error,
        "trimesh_geometry_count": reload_geometry_count,
    }


def validate_texture_preservation(source_mesh, output_path):
    source_path = Path(source_mesh.metadata["source_glb"])
    source_document, source_binary = read_glb(source_path)
    output_document, output_binary = read_glb(output_path)
    processed_images = {texture.image_index: texture.data for texture in source_mesh.textures}
    expected_hashes = {
        hashlib.sha256(
            processed_images.get(index, _image_bytes(source_path, source_document, source_binary, image)[0])
        ).hexdigest()
        for index, image in enumerate(source_document.get("images", []))
    }
    output_hashes = _image_hashes(output_path, output_document, output_binary)
    output_uv_count = 0
    for mesh in output_document.get("meshes", []):
        for primitive in mesh.get("primitives", []):
            accessor = primitive.get("attributes", {}).get("TEXCOORD_0")
            if accessor is not None:
                output_uv_count += output_document["accessors"][accessor]["count"]
    source_uv_count = 0 if source_mesh.uv is None else len(source_mesh.uv)
    return {
        "uv_count_unchanged": output_uv_count == source_uv_count,
        "source_uv_count": source_uv_count,
        "output_uv_count": output_uv_count,
        "texture_images_preserved": expected_hashes.issubset(output_hashes),
        "texture_images_match_processed_mesh": expected_hashes.issubset(output_hashes),
        "source_image_count": len(expected_hashes),
        "output_image_count": len(output_hashes),
        "material_count_preserved": len(output_document.get("materials", [])) >= len(source_mesh.materials),
    }
