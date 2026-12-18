"""Strict, CPU-side glTF scene evaluation used by the CUDA renderer.

The evaluator deliberately keeps glTF primitives separate.  Joining them into
an atlas loses material boundaries and makes a rendered measurement ambiguous.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
import io

import numpy as np

from .glb import _image_bytes, read_accessor, read_glb
from .skinning import blend_skin_matrices, evaluate_nodes


@dataclass(frozen=True)
class MaterialBaseColor:
    index: int
    factor: np.ndarray
    texture: np.ndarray | None
    sampler: dict
    alpha_mode: str = "OPAQUE"
    alpha_cutoff: float = .5
    double_sided: bool = False
    ignored_unlit_features: tuple[str, ...] = ()


@dataclass(frozen=True)
class ScenePrimitive:
    node_index: int
    primitive_index: int
    material: MaterialBaseColor
    vertices: np.ndarray
    normals: np.ndarray | None
    uv: np.ndarray | None
    faces: np.ndarray
    colors: np.ndarray | None = None


@dataclass
class LoadedGLBScene:
    """Immutable source data and lazy materials scoped to one node execution."""
    path: Path
    document: dict
    binary: bytes
    materials: dict = field(default_factory=dict)
    normal_groups: object = None


def load_glb_scene(path: str | Path) -> LoadedGLBScene:
    path = Path(path)
    document, binary = read_glb(path)
    return LoadedGLBScene(path, document, binary)


def _decode_image(data: bytes, mime_type: str | None) -> np.ndarray:
    try:
        from PIL import Image
        image = Image.open(io.BytesIO(data)).convert("RGBA")
    except Exception as exc:  # decoder errors must not turn into a grey proxy
        raise ValueError(f"unsupported baseColor image ({mime_type or 'unknown'}): {exc}") from exc
    return np.asarray(image, dtype=np.uint8)


def _material(document, binary, path: Path, index: int | None) -> MaterialBaseColor:
    if index is None:
        return MaterialBaseColor(-1, np.ones(4, np.float32), None, {})
    materials = document.get("materials", [])
    if not isinstance(index, int) or index < 0 or index >= len(materials):
        raise ValueError(f"primitive references out-of-range material {index}")
    material = materials[index]
    if material.get("alphaMode", "OPAQUE") not in {"OPAQUE", "MASK"}:
        raise ValueError(f"material {index} alphaMode {material.get('alphaMode')} is unsupported")
    pbr = material.get("pbrMetallicRoughness", {})
    if material.get("extensions"):
        raise ValueError(f"material {index} uses unsupported material extensions")
    ignored = tuple(key for key in ("normalTexture", "occlusionTexture", "emissiveTexture") if key in material)
    ignored += tuple(key for key in ("metallicFactor", "roughnessFactor", "metallicRoughnessTexture") if key in pbr)
    factor = np.asarray(pbr.get("baseColorFactor", (1, 1, 1, 1)), dtype=np.float32)
    if factor.shape != (4,) or not np.isfinite(factor).all():
        raise ValueError(f"material {index} has invalid baseColorFactor")
    cutoff = float(material.get("alphaCutoff", .5))
    if not np.isfinite(cutoff) or not 0 <= cutoff <= 1:
        raise ValueError(f"material {index} has invalid alphaCutoff")
    info = pbr.get("baseColorTexture")
    if not info:
        return MaterialBaseColor(index, factor, None, {}, material.get("alphaMode", "OPAQUE"), cutoff, bool(material.get("doubleSided", False)), ignored)
    if set(info) - {"index", "texCoord"} or info.get("texCoord", 0) != 0:
        raise ValueError(f"material {index} has unsupported baseColor texture transform or texCoord")
    textures = document.get("textures", [])
    if not isinstance(info.get("index"), int) or not 0 <= info["index"] < len(textures):
        raise ValueError(f"material {index} references an out-of-range baseColor texture")
    texture = textures[info["index"]]
    if texture.get("extensions") or "source" not in texture:
        raise ValueError(f"material {index} uses an unsupported texture source")
    images = document.get("images", [])
    if not isinstance(texture["source"], int) or not 0 <= texture["source"] < len(images):
        raise ValueError(f"material {index} references an out-of-range image")
    image = images[texture["source"]]
    data, mime = _image_bytes(path, document, binary, image)
    sampler_index = texture.get("sampler")
    samplers = document.get("samplers", [])
    if sampler_index is not None and (not isinstance(sampler_index, int) or not 0 <= sampler_index < len(samplers)):
        raise ValueError(f"material {index} references an out-of-range sampler")
    sampler = samplers[sampler_index] if sampler_index is not None else {}
    if set(sampler) - {"magFilter", "minFilter", "wrapS", "wrapT", "name"}:
        raise ValueError(f"material {index} has unsupported sampler fields")
    return MaterialBaseColor(index, factor, _decode_image(data, mime), dict(sampler), material.get("alphaMode", "OPAQUE"), cutoff, bool(material.get("doubleSided", False)), ignored)


def _normal_transform(normal, matrix):
    linear = np.asarray(matrix, dtype=np.float64)[:3, :3]
    result = np.asarray(normal, dtype=np.float64) @ np.linalg.inv(linear)
    length = np.linalg.norm(result, axis=1, keepdims=True)
    return (result / np.maximum(length, 1e-12)).astype(np.float32)


def _geometric_vertex_normals(vertices, faces):
    """Area-weighted normals, welded across exactly coincident UV seam positions.

    glTF permits a primitive without NORMAL.  The measurement buffer must then
    describe the actual triangle surface, rather than a synthetic axis normal.
    Position morphs without matching NORMAL deltas use this same policy after
    deformation so their normal buffer follows the evaluated geometry.
    """
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    if faces.ndim != 2 or faces.shape[1] != 3 or (faces < 0).any() or (faces >= len(vertices)).any():
        raise ValueError("triangle indices are invalid for geometric normal generation")
    triangles = vertices[faces]
    face_normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    accumulated = np.zeros_like(vertices)
    for corner in range(3):
        np.add.at(accumulated, faces[:, corner], face_normals)
    # UV seams may duplicate a position. Weld only exact coordinates, keeping
    # intentional geometric splits whose source positions differ untouched.
    _, welded = np.unique(vertices, axis=0, return_inverse=True)
    welded_normals = np.zeros((int(welded.max(initial=-1)) + 1, 3), dtype=np.float64)
    np.add.at(welded_normals, welded, accumulated)
    result = welded_normals[welded]
    lengths = np.linalg.norm(result, axis=1, keepdims=True)
    # An isolated or wholly degenerate vertex cannot rasterize a real triangle;
    # retain zero rather than inventing an axis direction for it.
    return np.divide(result, lengths, out=np.zeros_like(result), where=lengths > 1e-12).astype(np.float32)


def _smooth_normal_groups(primitives, cross_primitive=False):
    """Fixed preparation adjacency; never weld incidental animated contacts.

    Only already matching authored normals may share a group. A complete
    cluster diameter check prevents transitive proximity from merging sharp
    creases or distinct sheets.
    """
    from scipy.spatial import cKDTree
    offsets = np.cumsum([0] + [len(p.vertices) for p in primitives])
    points = np.concatenate([p.vertices for p in primitives]).astype(float)
    normals = np.concatenate([p.normals for p in primitives]).astype(float)
    if not np.isfinite(points).all() or not np.isfinite(normals).all():
        raise ValueError("normal grouping requires finite preparation geometry and normals")
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-30)
    parent = np.arange(len(points)); labels = np.repeat(np.arange(len(primitives)), np.diff(offsets))
    members = {}
    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i
    # Unreferenced accessor rows have no surface adjacency. In particular,
    # completing their NORMAL vectors must not change a used cluster's diameter.
    referenced = np.concatenate([np.unique(p.faces) + offset
        for p, offset in zip(primitives, offsets)]).astype(np.int64)
    pairs = cKDTree(points[referenced]).query_pairs(
        2e-6 if cross_primitive else 0., output_type="ndarray")
    for a, b in referenced[pairs]:
        if not cross_primitive and labels[a] != labels[b]:
            continue
        if np.linalg.norm(normals[a]-normals[b]) > 2e-5:
            continue
        a, b = root(a), root(b)
        if a == b: continue
        aa, bb = members.get(a, [a]), members.get(b, [b])
        if (np.max(np.linalg.norm(points[aa, None]-points[bb], axis=2)) > (2e-6 if cross_primitive else 0.)
                or np.max(np.linalg.norm(normals[aa, None]-normals[bb], axis=2)) > 2e-5):
            continue
        parent[b] = a; members[a] = aa+bb; members.pop(b, None)
    _, group = np.unique([root(i) for i in range(len(points))], return_inverse=True)
    return offsets, group


def _area_normal_sums(primitives, offsets, groups):
    sums = np.zeros((int(groups.max(initial=-1))+1, 3), dtype=float)
    for primitive, offset in zip(primitives, offsets):
        tri = primitive.vertices[primitive.faces].astype(float)
        area = np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])
        for k in range(3):
            np.add.at(sums, groups[offset+primitive.faces[:, k]], area)
    return sums


def _transport_scene_normals(before, after, grouping, authored=None):
    offsets, groups = grouping
    old = _area_normal_sums(before, offsets, groups)
    new = _area_normal_sums(after, offsets, groups)
    if not np.isfinite(old).all() or not np.isfinite(new).all():
        raise ValueError("normal transport geometry must be finite")
    old_length = np.linalg.norm(old, axis=1); new_length = np.linalg.norm(new, axis=1)
    valid = (old_length > 1e-20) & (new_length > 1e-20)
    u = old/np.maximum(old_length[:, None], 1e-30)
    v = new/np.maximum(new_length[:, None], 1e-30)
    cross = np.cross(u, v); dot = np.clip(np.sum(u*v, axis=1), -1., 1.)
    sine = np.linalg.norm(cross, axis=1)
    antipodal = valid & (dot < 0) & (sine <= 1e-12)
    active = valid & np.any(old != new, axis=1)
    result = []
    for part, (p, offset) in enumerate(zip(after, offsets)):
        if authored is not None and not authored[part]:
            result.append(p); continue
        g = groups[offset:offset+len(p.vertices)]
        normal = p.normals.astype(float).copy(); ids = np.flatnonzero(active[g])
        c = cross[g[ids]]; n = normal[ids]
        axis = c/np.maximum(sine[g[ids], None], 1e-30)
        cosine = dot[g[ids], None]
        normal[ids] = n*cosine + np.cross(c, n) + axis*np.sum(axis*n, axis=1, keepdims=True)*(1.-cosine)
        flipped = ids[antipodal[g[ids]]]
        if len(flipped):
            direction = u[g[flipped]]
            seed = np.eye(3)[np.argmin(abs(direction), axis=1)]
            axis = np.cross(direction, seed)
            axis /= np.linalg.norm(axis, axis=1, keepdims=True)
            original = p.normals[flipped].astype(float)
            normal[flipped] = 2*axis*np.sum(axis*original, axis=1, keepdims=True)-original
        length = np.linalg.norm(normal[ids], axis=1, keepdims=True)
        normal[ids] = np.divide(normal[ids], length, out=np.zeros_like(normal[ids]), where=length > 1e-30)
        result.append(replace(p, normals=normal.astype(np.float32)))
    return result


def evaluate_glb_scene(path: str | Path | LoadedGLBScene, *, animation_index: int | None = None,
                       time: float | None = None, world_transform=None, compute_normals: bool = True,
                       _normal_mode: str = "render") -> list[ScenePrimitive]:
    """Evaluate every triangle primitive, applying morph targets before skinning.

    Authored normals follow POSITION-only morphs through geometric normal
    transport; declared MeRiTA smooth joins share fixed preparation groups.
    Sparse accessors, texture transforms and material channels that cannot be
    represented by this unlit measurement renderer fail at the input boundary.
    ``compute_normals=False`` is bounds-only: it returns identical evaluated
    world positions with ``normals=None`` and must never be sent to a renderer.
    """
    source = path if isinstance(path, LoadedGLBScene) else load_glb_scene(path)
    if _normal_mode not in {"render", "baseline", "preparation"}:
        raise ValueError("invalid internal normal evaluation mode")
    if not isinstance(compute_normals, bool):
        raise ValueError("compute_normals must be boolean")
    path, document, binary = source.path, source.document, source.binary
    world, animated_weights = evaluate_nodes(document, binary, animation_index, time)
    extra = np.eye(4) if world_transform is None else np.asarray(world_transform, dtype=np.float64)
    if extra.shape != (4, 4) or not np.isfinite(extra).all():
        raise ValueError("world_transform must be a finite 4x4 matrix")
    result = []
    needs_normal_transport = False
    # Only nodes reachable from the selected scene are rendered.
    for node_index in sorted(world):
        node = document["nodes"][node_index]
        if "mesh" not in node:
            continue
        mesh = document["meshes"][node["mesh"]]
        weights = animated_weights.get(node_index, node.get("weights", mesh.get("weights")))
        skin = document.get("skins", [])[node["skin"]] if "skin" in node else None
        joint_matrices = None
        if skin is not None:
            joints = skin["joints"]
            ibm = (read_accessor(document, binary, skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)
                   if "inverseBindMatrices" in skin else np.broadcast_to(np.eye(4), (len(joints), 4, 4)).copy())
            if len(joints) != len(ibm):
                raise ValueError("skin joint and inverse bind matrix counts differ")
            joint_matrices = np.stack([world[joint] @ ibm[i] for i, joint in enumerate(joints)])
        for primitive_index, primitive in enumerate(mesh.get("primitives", [])):
            if primitive.get("mode", 4) != 4:
                raise ValueError("only triangle-list glTF primitives are supported")
            attributes = primitive.get("attributes", {})
            if "POSITION" not in attributes:
                raise ValueError("primitive lacks POSITION")
            vertices = read_accessor(document, binary, attributes["POSITION"]).astype(np.float64)
            faces = (read_accessor(document, binary, primitive["indices"]).astype(np.int64).reshape(-1, 3)
                     if "indices" in primitive else np.arange(len(vertices)).reshape(-1, 3))
            normals = read_accessor(document, binary, attributes["NORMAL"]).astype(np.float64) if compute_normals and "NORMAL" in attributes else None
            targets = primitive.get("targets", [])
            position_morph_without_normals = False
            if weights is not None:
                if len(weights) != len(targets):
                    raise ValueError("morph weight count does not match primitive targets")
                for amount, target in zip(weights, targets):
                    if _normal_mode == "preparation" or (_normal_mode == "baseline" and "NORMAL" not in target):
                        continue
                    if amount and "POSITION" in target:
                        vertices += float(amount) * read_accessor(document, binary, target["POSITION"])
                        position_morph_without_normals |= compute_normals and normals is not None and "NORMAL" not in target
                    if compute_normals and amount and normals is not None and "NORMAL" in target:
                        normals += float(amount) * read_accessor(document, binary, target["NORMAL"])
            needs_normal_transport |= position_morph_without_normals
            if compute_normals and normals is None:
                normals = _geometric_vertex_normals(vertices, faces)
            if skin is not None:
                if "JOINTS_0" not in attributes or "WEIGHTS_0" not in attributes:
                    raise ValueError("skinned primitive lacks JOINTS_0/WEIGHTS_0")
                joints = read_accessor(document, binary, attributes["JOINTS_0"]).astype(np.int64)
                skin_weights = read_accessor(document, binary, attributes["WEIGHTS_0"]).astype(np.float64)
                if "JOINTS_1" in attributes or "WEIGHTS_1" in attributes:
                    if "JOINTS_1" not in attributes or "WEIGHTS_1" not in attributes:
                        raise ValueError("JOINTS_1 and WEIGHTS_1 must be present together")
                    joints = np.concatenate((joints, read_accessor(document, binary, attributes["JOINTS_1"]).astype(np.int64)), axis=1)
                    skin_weights = np.concatenate((skin_weights, read_accessor(document, binary, attributes["WEIGHTS_1"]).astype(np.float64)), axis=1)
                total = skin_weights.sum(1, keepdims=True)
                if np.any(total <= 0): raise ValueError("skinned primitive has zero skin weights")
                skin_weights /= total
                blended = blend_skin_matrices(joints, skin_weights, joint_matrices)
                vertices = np.einsum("vij,vj->vi", blended, np.c_[vertices, np.ones(len(vertices))])[:, :3]
                if compute_normals:
                    # Batched inverse-transpose replaces hundreds of thousands of
                    # Python calls per pose and avoids computing LBS twice.
                    transformed = np.empty_like(normals)
                    for begin in range(0, len(normals), 65536):
                        end = begin + 65536
                        transformed[begin:end] = np.linalg.solve(
                            blended[begin:end, :3, :3].transpose(0, 2, 1), normals[begin:end, :, None])[..., 0]
                    normals = transformed / np.maximum(np.linalg.norm(transformed, axis=1, keepdims=True), 1e-12)
            else:
                matrix = world[node_index]
                vertices = (matrix @ np.c_[vertices, np.ones(len(vertices))].T).T[:, :3]
                if compute_normals: normals = _normal_transform(normals, matrix)
            vertices = (extra @ np.c_[vertices, np.ones(len(vertices))].T).T[:, :3]
            if compute_normals: normals = _normal_transform(normals, extra)
            uv = read_accessor(document, binary, attributes["TEXCOORD_0"]).astype(np.float32) if compute_normals and "TEXCOORD_0" in attributes else None
            colors = None
            if "COLOR_0" in attributes:
                colors = read_accessor(document, binary, attributes["COLOR_0"]).astype(np.float32)
                if colors.ndim != 2 or colors.shape[0] != len(vertices) or colors.shape[1] not in (3, 4):
                    raise ValueError("COLOR_0 must be a per-vertex VEC3 or VEC4 accessor")
                if not np.isfinite(colors).all() or np.any(colors < 0) or np.any(colors > 1):
                    raise ValueError("COLOR_0 must contain finite normalized [0,1] values")
                if colors.shape[1] == 3:
                    colors = np.c_[colors, np.ones(len(colors), dtype=np.float32)]
            material_index = primitive.get("material")
            if material_index not in source.materials:
                source.materials[material_index] = _material(document, binary, path, material_index)
            material = source.materials[material_index]
            if material.texture is not None and "TEXCOORD_0" not in attributes:
                raise ValueError("baseColor texture requires TEXCOORD_0")
            result.append(ScenePrimitive(node_index, primitive_index, material, vertices.astype(np.float32),
                                         normals.astype(np.float32) if compute_normals else None, uv, faces, colors))
    if not result:
        raise ValueError("GLB scene contains no renderable triangle primitives")
    if needs_normal_transport and _normal_mode == "render":
        baseline = evaluate_glb_scene(source, animation_index=animation_index, time=time,
            world_transform=world_transform, _normal_mode="baseline")
        if source.normal_groups is None:
            preparation = evaluate_glb_scene(source, _normal_mode="preparation")
            source.normal_groups = _smooth_normal_groups(preparation, bool(
                document.get("extras", {}).get("merita_native_character")))
        authored = ["NORMAL" in document["meshes"][document["nodes"][p.node_index]["mesh"]]["primitives"][p.primitive_index]["attributes"] for p in result]
        result = _transport_scene_normals(baseline, result, source.normal_groups, authored)
    return result
