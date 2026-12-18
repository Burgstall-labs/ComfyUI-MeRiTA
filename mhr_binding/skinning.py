from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .glb import _node_matrix, read_accessor, read_glb


@dataclass
class SkinnedMeshFrame:
    path: Path
    document: dict
    binary: bytes
    animation_index: int | None
    time: float | None
    mesh_node: int
    mesh_index: int
    primitive_index: int
    skin_index: int
    rest_vertices: np.ndarray
    morphed_vertices: np.ndarray
    posed_vertices: np.ndarray
    faces: np.ndarray
    joint_indices: np.ndarray
    weights: np.ndarray
    joint_nodes: np.ndarray
    inverse_bind_matrices: np.ndarray
    joint_skin_matrices_world: np.ndarray
    mesh_world_matrix: np.ndarray
    node_world_matrices: dict[int, np.ndarray]
    morph_weights: np.ndarray | None

    @property
    def height(self) -> float:
        return float(np.ptp(self.posed_vertices[:, 1]))


def _default_trs(node: dict):
    return (
        np.asarray(node.get("translation", (0.0, 0.0, 0.0)), dtype=np.float64),
        np.asarray(node.get("rotation", (0.0, 0.0, 0.0, 1.0)), dtype=np.float64),
        np.asarray(node.get("scale", (1.0, 1.0, 1.0)), dtype=np.float64),
    )


def _trs_matrix(translation, rotation, scale):
    return _node_matrix({
        "translation": translation,
        "rotation": rotation,
        "scale": scale,
    })


def _slerp(left, right, amount):
    left = left / np.linalg.norm(left)
    right = right / np.linalg.norm(right)
    dot = float(np.dot(left, right))
    if dot < 0:
        right = -right
        dot = -dot
    if dot > 0.9995:
        result = left + amount * (right - left)
        return result / np.linalg.norm(result)
    angle = np.arccos(np.clip(dot, -1.0, 1.0))
    return (np.sin((1 - amount) * angle) * left + np.sin(amount * angle) * right) / np.sin(angle)


def _sample_channel(times, values, time, interpolation, rotation=False):
    if time <= times[0]:
        return values[0].copy()
    if time >= times[-1]:
        return values[-1].copy()
    left = int(np.searchsorted(times, time, side="right") - 1)
    right = left + 1
    if interpolation == "STEP":
        return values[left].copy()
    if interpolation != "LINEAR":
        raise ValueError(f"unsupported glTF animation interpolation: {interpolation}")
    amount = float((time - times[left]) / (times[right] - times[left]))
    if rotation:
        return _slerp(values[left], values[right], amount)
    return values[left] * (1 - amount) + values[right] * amount


def evaluate_nodes(document, binary, animation_index=None, time=None):
    nodes = document.get("nodes", [])
    local = {index: _node_matrix(node) for index, node in enumerate(nodes)}
    morph_weights = {}

    if animation_index is not None:
        if time is None:
            raise ValueError("animation time is required when an animation is selected")
        animation = document["animations"][animation_index]
        animated_trs = {index: list(_default_trs(node)) for index, node in enumerate(nodes)}
        animated_nodes = set()

        for channel in animation.get("channels", []):
            target = channel["target"]
            if "node" not in target:
                continue
            node_index = target["node"]
            path = target["path"]
            sampler = animation["samplers"][channel["sampler"]]
            times = read_accessor(document, binary, sampler["input"]).astype(np.float64)
            values = read_accessor(document, binary, sampler["output"]).astype(np.float64)
            if path == "weights":
                values = values.reshape(len(times), -1)
                morph_weights[node_index] = _sample_channel(
                    times, values, time, sampler.get("interpolation", "LINEAR")
                )
                continue
            slot = {"translation": 0, "rotation": 1, "scale": 2}[path]
            animated_trs[node_index][slot] = _sample_channel(
                times,
                values,
                time,
                sampler.get("interpolation", "LINEAR"),
                rotation=path == "rotation",
            )
            animated_nodes.add(node_index)

        for node_index in animated_nodes:
            local[node_index] = _trs_matrix(*animated_trs[node_index])

    if document.get("scenes"):
        roots = document["scenes"][document.get("scene", 0)].get("nodes", [])
    else:
        children = {child for node in nodes for child in node.get("children", [])}
        roots = [index for index in range(len(nodes)) if index not in children]

    world = {}

    def visit(index, parent):
        world[index] = parent @ local[index]
        for child in nodes[index].get("children", []):
            visit(child, world[index])

    for root in roots:
        visit(root, np.eye(4, dtype=np.float64))
    return world, morph_weights


def animation_range(document, binary, animation_index=0):
    animation = document["animations"][animation_index]
    inputs = {sampler["input"] for sampler in animation.get("samplers", [])}
    times = [read_accessor(document, binary, index) for index in inputs]
    return float(min(value.min() for value in times)), float(max(value.max() for value in times))


def blend_skin_matrices(joint_indices, weights, joint_matrices):
    if joint_indices.shape != weights.shape:
        raise ValueError("joint indices and weights must have the same shape")
    if len(joint_indices) and (joint_indices.min() < 0 or joint_indices.max() >= len(joint_matrices)):
        raise ValueError("joint index is outside the skin joint array")
    return np.sum(joint_matrices[joint_indices] * weights[:, :, None, None], axis=1)


def forward_skin(vertices, joint_indices, weights, joint_matrices):
    matrices = blend_skin_matrices(joint_indices, weights, joint_matrices)
    homogeneous = np.concatenate((np.asarray(vertices, dtype=np.float64), np.ones((len(vertices), 1))), axis=1)
    return np.einsum("nij,nj->ni", matrices, homogeneous)[:, :3]


def inverse_skin(vertices, joint_indices, weights, joint_matrices):
    matrices = blend_skin_matrices(joint_indices, weights, joint_matrices)
    condition = np.linalg.cond(matrices[:, :3, :3])
    if not np.isfinite(condition).all():
        raise ValueError("blended skin matrix is singular")
    homogeneous = np.concatenate((np.asarray(vertices, dtype=np.float64), np.ones((len(vertices), 1))), axis=1)
    rest = np.einsum("nij,nj->ni", np.linalg.inv(matrices), homogeneous)[:, :3]
    return rest, condition


def rebind_for_weights(vertices, normals, old, new):
    """Bind-space rows that pose identically under blended skin matrices ``new`` as under ``old``.

    posed = A_old v = A_new v'  ->  v' = A_new^-1 A_old v; normals skin with the inverse transpose.
    """
    posed = np.einsum("nij,nj->ni", old, np.c_[vertices, np.ones(len(vertices))])
    rebound = np.linalg.solve(new, posed[..., None])[:, :3, 0]
    posed_normals = np.linalg.solve(old[:, :3, :3].transpose(0, 2, 1), normals[:, :, None])[..., 0]
    rebound_normals = np.einsum("nji,nj->ni", new[:, :3, :3], posed_normals)
    # A degenerate (zero) input normal stays zero instead of becoming NaN.
    return rebound, rebound_normals / np.maximum(np.linalg.norm(rebound_normals, axis=1, keepdims=True), 1e-12)


def reconstruction_metrics(expected, actual, body_height):
    errors = np.linalg.norm(np.asarray(expected) - np.asarray(actual), axis=1)
    scale = body_height if body_height > 0 else 1.0
    return {
        "mean": float(errors.mean()),
        "median": float(np.median(errors)),
        "p95": float(np.percentile(errors, 95)),
        "max": float(errors.max(initial=0.0)),
        "mean_over_height": float(errors.mean() / scale),
        "p95_over_height": float(np.percentile(errors, 95) / scale),
    }


def _mesh_node(document, mesh_node=None):
    if mesh_node is not None:
        node = document["nodes"][mesh_node]
        if "mesh" not in node or "skin" not in node:
            raise ValueError("selected node is not a skinned mesh")
        return mesh_node
    for index, node in enumerate(document.get("nodes", [])):
        if "mesh" in node and "skin" in node:
            return index
    raise ValueError("GLB does not contain a skinned mesh node")


def load_skinned_mesh_frame(
    path: str | Path,
    *,
    animation_index: int | None = None,
    time: float | None = None,
    mesh_node: int | None = None,
    primitive_index: int = 0,
) -> SkinnedMeshFrame:
    path = Path(path)
    document, binary = read_glb(path)
    mesh_node = _mesh_node(document, mesh_node)
    node = document["nodes"][mesh_node]
    mesh_index = node["mesh"]
    skin_index = node["skin"]
    primitive = document["meshes"][mesh_index]["primitives"][primitive_index]
    attributes = primitive["attributes"]

    rest_vertices = read_accessor(document, binary, attributes["POSITION"]).astype(np.float64)
    if "indices" in primitive:
        faces = read_accessor(document, binary, primitive["indices"]).astype(np.int64).reshape(-1, 3)
    else:
        faces = np.arange(len(rest_vertices), dtype=np.int64).reshape(-1, 3)

    joint_parts = [read_accessor(document, binary, attributes["JOINTS_0"]).astype(np.int64)]
    weight_parts = [read_accessor(document, binary, attributes["WEIGHTS_0"]).astype(np.float64)]
    if "JOINTS_1" in attributes or "WEIGHTS_1" in attributes:
        if "JOINTS_1" not in attributes or "WEIGHTS_1" not in attributes:
            raise ValueError("JOINTS_1 and WEIGHTS_1 must be present together")
        joint_parts.append(read_accessor(document, binary, attributes["JOINTS_1"]).astype(np.int64))
        weight_parts.append(read_accessor(document, binary, attributes["WEIGHTS_1"]).astype(np.float64))
    joint_indices = np.concatenate(joint_parts, axis=1)
    weights = np.concatenate(weight_parts, axis=1)
    totals = weights.sum(axis=1, keepdims=True)
    if np.any(totals <= 0):
        raise ValueError("skinned mesh contains a vertex with no skin weight")
    weights /= totals

    world, animated_morph_weights = evaluate_nodes(document, binary, animation_index, time)
    skin = document["skins"][skin_index]
    joint_nodes = np.asarray(skin["joints"], dtype=np.int64)
    inverse_bind_matrices = read_accessor(document, binary, skin["inverseBindMatrices"]).astype(np.float64)
    inverse_bind_matrices = inverse_bind_matrices.reshape(-1, 4, 4).transpose(0, 2, 1)
    if len(joint_nodes) != len(inverse_bind_matrices):
        raise ValueError("skin joint and inverse bind matrix counts differ")
    joint_skin_matrices_world = np.stack([
        world[int(joint_node)] @ inverse_bind_matrices[index]
        for index, joint_node in enumerate(joint_nodes)
    ])

    mesh = document["meshes"][mesh_index]
    morph_weights = animated_morph_weights.get(mesh_node)
    if morph_weights is None and ("weights" in node or "weights" in mesh):
        morph_weights = np.asarray(node.get("weights", mesh.get("weights")), dtype=np.float64)
    morphed_vertices = rest_vertices.copy()
    if morph_weights is not None:
        targets = primitive.get("targets", [])
        if len(morph_weights) != len(targets):
            raise ValueError("morph animation width does not match mesh target count")
        for amount, target in zip(morph_weights, targets):
            if amount and "POSITION" in target:
                morphed_vertices += amount * read_accessor(document, binary, target["POSITION"])

    posed_vertices = forward_skin(morphed_vertices, joint_indices, weights, joint_skin_matrices_world)
    return SkinnedMeshFrame(
        path=path,
        document=document,
        binary=binary,
        animation_index=animation_index,
        time=time,
        mesh_node=mesh_node,
        mesh_index=mesh_index,
        primitive_index=primitive_index,
        skin_index=skin_index,
        rest_vertices=rest_vertices,
        morphed_vertices=morphed_vertices,
        posed_vertices=posed_vertices,
        faces=faces,
        joint_indices=joint_indices,
        weights=weights,
        joint_nodes=joint_nodes,
        inverse_bind_matrices=inverse_bind_matrices,
        joint_skin_matrices_world=joint_skin_matrices_world,
        mesh_world_matrix=world[mesh_node],
        node_world_matrices=world,
        morph_weights=morph_weights,
    )


