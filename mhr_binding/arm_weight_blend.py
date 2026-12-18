"""Blend hard skin-weight seams on the arms while keeping the T-pose.

Weight transfer leaves sharp jumps between the clavicle, arm and torso
chains; under motion they tear the cloth at the armpits, elbows and cuffs.
Around those jumps the body's weights are Laplacian-blended, limited to
vertices dominated by the clavicle/arm chains (fingers and head excluded) and
kept clear of every other primitive (neck join, MHR hands with their
duplicated cuff ring), which stay byte-identical.  Each changed vertex gets a
new bind-space POSITION/NORMAL from the blended skin matrix at the hold pose,
so the T-pose is reproduced and only the motion changes.

The hold pose is animation 0 at t=0, or the node rest pose when the GLB has
no animation: a rigged T-pose rests in the same pose that the bridged motion
holds at its start, so both files receive identical bind data.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from .correspondence import _top_influences
from .export import _write_glb
from .glb import read_accessor, read_glb
from .skinning import blend_skin_matrices, evaluate_nodes, forward_skin, rebind_for_weights

# MHR skin indices: clavicles root the arm chains, wrists root the fingers,
# the neck roots the head.
_CLAVICLES = (38, 74)
_WRISTS = (42, 78)
_NECK = 110
_JUMP = .3
_RINGS = 12
_ITERATIONS = 120
_AMOUNT = .5
_MARGIN = .03


def _subtree(parents, root):
    out, stack = {root}, [root]
    while stack:
        joint = stack.pop()
        children = [index for index, parent in enumerate(parents) if parent == joint]
        out.update(children)
        stack.extend(children)
    return out


def _overwrite(document, binary, accessor_index, values):
    accessor = document["accessors"][accessor_index]
    view = document["bufferViews"][accessor["bufferView"]]
    data = np.ascontiguousarray(values).tobytes()
    if "byteStride" in view or len(data) != view["byteLength"] - accessor.get("byteOffset", 0):
        raise ValueError("arm weight blend requires tightly packed body attributes")
    offset = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
    binary[offset:offset + len(data)] = data


def blend_arm_weights(rigged_path, output_path, *, mode="legacy"):
    """Write blended weights, preserving the hold pose and protected primitives.

    ``experimental_torso_transition`` permits both sides of an arm/torso
    boundary to diffuse over a wider topological neighbourhood. It is a
    separate saved-artifact experiment, not a production default or a motion
    quality acceptance. Callers must audit the resulting animation.
    """
    if mode not in ("legacy", "experimental_torso_transition"):
        raise ValueError("unsupported arm weight blend mode")
    rings = _RINGS if mode == "legacy" else 32
    iterations = _ITERATIONS if mode == "legacy" else 480
    document, original_binary = read_glb(rigged_path)
    binary = bytearray(original_binary)
    mesh_nodes = [index for index, node in enumerate(document["nodes"]) if "mesh" in node]
    if len(mesh_nodes) != 1 or "skin" not in document["nodes"][mesh_nodes[0]] or len(document.get("skins", [])) != 1:
        raise ValueError("arm weight blend requires one skinned mesh node")
    primitives = document["meshes"][document["nodes"][mesh_nodes[0]]["mesh"]]["primitives"]
    skin = document["skins"][0]
    joint_count = len(skin["joints"])
    slot = {node: joint for joint, node in enumerate(skin["joints"])}
    parent_node = {child: index for index, node in enumerate(document["nodes"]) for child in node.get("children", [])}
    parents = [slot.get(parent_node.get(node), -1) for node in skin["joints"]]
    fingers = set().union(*(_subtree(parents, wrist) - {wrist} for wrist in _WRISTS))
    arms = set().union(*(_subtree(parents, clavicle) for clavicle in _CLAVICLES)) - fingers
    excluded_joints = list(fingers | _subtree(parents, _NECK))

    def skin_rows(attributes):
        joints = np.concatenate([read_accessor(document, original_binary, attributes[key]).astype(np.int64)
                                 for key in ("JOINTS_0", "JOINTS_1") if key in attributes], axis=1)
        weights = np.concatenate([read_accessor(document, original_binary, attributes[key])
                                  for key in ("WEIGHTS_0", "WEIGHTS_1") if key in attributes], axis=1)
        return joints, weights

    # The body is the primitive carrying the arms.
    dominant_counts = []
    for primitive in primitives:
        joints, weights = skin_rows(primitive["attributes"])
        dominant_counts.append(np.isin(joints[np.arange(len(joints)), weights.argmax(1)], list(arms)).sum())
    body_index = int(np.argmax(dominant_counts))
    body = primitives[body_index]
    if body.get("targets"):
        raise ValueError("arm weight blend does not support morph targets on the body")
    attributes = body["attributes"]
    mutable_accessors = {index for name, index in attributes.items()
                         if name in {'POSITION', 'NORMAL', 'JOINTS_0', 'JOINTS_1', 'WEIGHTS_0', 'WEIGHTS_1'}}
    for mesh in document['meshes']:
        for primitive in mesh['primitives']:
            if primitive is not body and mutable_accessors.intersection(primitive['attributes'].values()):
                raise ValueError('arm weight blend cannot overwrite accessors shared with protected primitives')
    vertices = read_accessor(document, original_binary, attributes["POSITION"]).astype(np.float64)
    normals = read_accessor(document, original_binary, attributes["NORMAL"]).astype(np.float64)
    faces = read_accessor(document, original_binary, body["indices"]).astype(np.int64).reshape(-1, 3)
    joints, stored_weights = skin_rows(attributes)
    weights = stored_weights.astype(np.float64)
    weights /= weights.sum(1, keepdims=True)
    max_influences = joints.shape[1]

    # Coincident rows (UV seams) are welded so they blend as one vertex.
    _, weld = np.unique(vertices, axis=0, return_inverse=True)
    weld = weld.reshape(-1)
    count = int(weld.max()) + 1
    first = np.full(count, len(weld))
    np.minimum.at(first, weld, np.arange(len(weld)))
    dense = np.zeros((count, joint_count))
    np.add.at(dense, (np.repeat(weld, max_influences), joints.ravel()), weights.ravel())
    dense /= dense.sum(1, keepdims=True)
    dominant = dense.argmax(1)

    edges = np.sort(np.concatenate((weld[faces[:, [0, 1]]], weld[faces[:, [1, 2]]], weld[faces[:, [2, 0]]])), axis=1)
    edges = np.unique(edges[edges[:, 0] != edges[:, 1]], axis=0)
    hard = np.abs(dense[edges[:, 0]] - dense[edges[:, 1]]).sum(1) > _JUMP
    hard_before = int(hard.sum())

    others = [read_accessor(document, original_binary, primitive["attributes"]["POSITION"])
              for index, primitive in enumerate(primitives) if index != body_index]
    near_other = np.zeros(count, bool)
    if others:
        near_other = cKDTree(np.concatenate(others)).query(vertices[first], distance_upper_bound=_MARGIN)[0] < np.inf
    excluded = near_other | np.isin(dominant, excluded_joints)
    world, _ = evaluate_nodes(document, original_binary, 0 if document.get("animations") else None, 0.)
    ibm = read_accessor(document, original_binary, skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)
    joint_matrices = np.stack([world[node] @ ibm[joint] for joint, node in enumerate(skin["joints"])])
    graph_edges = edges
    bounds_report = None
    if mode == "legacy":
        excluded |= ~np.isin(dominant, list(arms))
    else:
        # The legacy dominant-joint mask freezes the torso endpoint of the
        # very torso/arm discontinuity being repaired. Seed only edges with
        # actual arm support, but permit diffusion on BOTH sides of that
        # boundary. Topological rings keep distant torso/leg seams untouched.
        points = forward_skin(vertices[first], joints[first], weights[first], joint_matrices)
        origins = np.stack([world[node][:3, 3] for node in skin['joints']])
        shoulders = [root + 1 if parents[root + 1] == root else root for root in _CLAVICLES]
        shoulder_points = origins[shoulders]
        axis = shoulder_points[1] - shoulder_points[0]
        span = float(np.linalg.norm(axis))
        if not np.isfinite(span) or span < 1e-6:
            raise ValueError('experimental arm transition requires separated shoulders')
        axis /= span
        projection = (points - shoulder_points.mean(0)) @ axis
        owner = (projection > 0).astype(np.int64)
        # Each side is a separate graph. A fixed medial strip prevents two
        # independently smoothed arm fields from meeting across the sternum.
        allowed = np.zeros(count, bool)
        seed_edges = np.zeros(len(edges), bool)
        radius_by_owner = np.zeros(2)
        capsules = []
        for side, (root, shoulder) in enumerate(zip(_CLAVICLES, shoulders)):
            arm_joints = list(_subtree(parents, root) - fingers)
            arm_support = dense[:, arm_joints].sum(1)
            # MHR elbow slots are 40/76. The skeletal segment and its scale
            # bound the repair to the upper arm, irrespective of mesh density.
            start, stop = origins[shoulder], origins[root + 2]
            delta = stop - start
            length = float(np.linalg.norm(delta))
            if length < 1e-6:
                if arm_support.max(initial=0.) > .05:
                    raise ValueError('experimental arm transition requires a nonzero upper arm')
                continue
            radius = .5 * length
            radius_by_owner[side] = radius
            t = np.clip(((points - start) @ delta) / (length * length), 0., 1.)
            distance = np.linalg.norm(points - (start + t[:, None] * delta), axis=1)
            # Preserve confident source interiors. Spatial proximity alone is
            # not evidence of a skinning transition: broad diffusion can give
            # torso-only rows half an arm's motion and distort the biceps.
            # Pin a whole UV-weld group if ANY original row is already pure.
            row_arm = (weights * np.isin(joints, arm_joints)).sum(1)
            low, high = np.full(count, np.inf), np.full(count, -np.inf)
            np.minimum.at(low, weld, row_arm)
            np.maximum.at(high, weld, row_arm)
            mixed = (low > .05) & (high < .95)
            side_allowed = (owner == side) & (distance <= radius) & (abs(projection) > .1 * span) & ~excluded & mixed
            allowed |= side_allowed
            transition = (arm_support[edges] > .05).any(1) & (arm_support[edges] < .85).any(1)
            seed_edges |= hard & transition & side_allowed[edges].all(1)
            capsules.append({'clavicle': root, 'shoulder': shoulder, 'elbow': root + 2,
                             'start_m': start.tolist(), 'stop_m': stop.tolist(),
                             'radius_m': radius, 'max_geodesic_reach_m': radius})
        hard = seed_edges
        excluded |= ~allowed
        graph_edges = edges[owner[edges[:, 0]] == owner[edges[:, 1]]]
        bounds_report = {'capsules': capsules, 'midline_guard_m': .1 * span,
                         'opposite_side_graph_edges': 0,
                         'source_interior_anchors': {'arm_support_at_most': .05, 'arm_support_at_least': .95}}

    seeds = np.zeros(count, bool)
    seeds[edges[hard].ravel()] = True
    seeds &= ~excluded
    adjacency = csr_matrix((np.ones(2 * len(graph_edges)), (np.r_[graph_edges[:, 0], graph_edges[:, 1]], np.r_[graph_edges[:, 1], graph_edges[:, 0]])),
                           shape=(count, count))
    region = seeds.copy()
    if mode == 'legacy':
        for _ in range(rings):
            region |= adjacency @ region.astype(np.float64) > 0
    elif seeds.any():
        metric_edges = graph_edges[~excluded[graph_edges].any(1)]
        lengths = np.linalg.norm(points[metric_edges[:, 0]] - points[metric_edges[:, 1]], axis=1)
        metric = csr_matrix((np.r_[lengths, lengths],
                             (np.r_[metric_edges[:, 0], metric_edges[:, 1]],
                              np.r_[metric_edges[:, 1], metric_edges[:, 0]])), shape=(count, count))
        distances = dijkstra(metric, directed=False, indices=np.flatnonzero(seeds),
                             min_only=True, limit=float(radius_by_owner.max()))
        region = distances <= radius_by_owner[owner]
    region &= ~excluded
    region_ids = np.flatnonzero(region)
    region_adjacency = adjacency[region_ids]
    region_degree = np.maximum(np.asarray(region_adjacency.sum(1)), 1)
    blended = dense.copy()
    for _ in range(iterations):
        blended[region_ids] = (1 - _AMOUNT) * blended[region_ids] + _AMOUNT * (region_adjacency @ blended) / region_degree
    region_joints, region_weights = _top_influences(blended[region_ids], max_influences)
    rows = np.flatnonzero(region[weld])
    row_slot = np.searchsorted(region_ids, weld[rows])
    new_joints, new_weights = joints.copy(), weights.copy()
    new_joints[rows], new_weights[rows] = region_joints[row_slot], region_weights[row_slot]
    written_weights = stored_weights.copy()  # unchanged rows keep their stored bytes
    written_weights[rows] = region_weights[row_slot]

    # Keep the hold pose.
    new_vertices, new_normals = vertices.copy(), normals.copy()
    new_vertices[rows], new_normals[rows] = rebind_for_weights(
        vertices[rows], normals[rows], blend_skin_matrices(joints[rows], weights[rows], joint_matrices),
        blend_skin_matrices(new_joints[rows], new_weights[rows], joint_matrices))
    if not all(np.isfinite(value).all() for value in (new_vertices, new_normals, written_weights)):
        raise ValueError("arm weight blend produced non-finite attributes")

    joint_dtype = read_accessor(document, original_binary, attributes["JOINTS_0"]).dtype
    for index, key in enumerate(("JOINTS_0", "JOINTS_1")[:max_influences // 4]):
        _overwrite(document, binary, attributes[key], new_joints[:, 4 * index:4 * index + 4].astype(joint_dtype))
        _overwrite(document, binary, attributes[key.replace("JOINTS", "WEIGHTS")],
                   written_weights[:, 4 * index:4 * index + 4].astype("<f4"))
    stored = new_vertices.astype("<f4")
    _overwrite(document, binary, attributes["POSITION"], stored)
    _overwrite(document, binary, attributes["NORMAL"], new_normals.astype("<f4"))
    document["accessors"][attributes["POSITION"]].update(min=stored.min(0).tolist(), max=stored.max(0).tolist())
    _write_glb(Path(output_path), document, bytes(binary))

    after = np.zeros((count, joint_count))
    np.add.at(after, (np.repeat(weld, max_influences), new_joints.ravel()), new_weights.ravel())
    after /= np.bincount(weld, minlength=count)[:, None]
    shift = np.linalg.norm(new_vertices[rows] - vertices[rows], axis=1)
    return {
        "schema": "merita_arm_weight_blend/v1",
        "mode": mode,
        "anatomical_bounds": bounds_report,
        "body_primitive": body_index,
        "settings": {"jump": _JUMP, "rings": rings if mode == 'legacy' else None,
                     "region_growth": 'topological_rings' if mode == 'legacy' else 'side_separated_bounded_geodesic',
                     "iterations": iterations, "amount": _AMOUNT, "margin_m": _MARGIN},
        "welded_vertices": count,
        "seed_vertices": int(seeds.sum()),
        "region_vertices": int(len(region_ids)),
        "excluded_near_other_primitives": int(near_other.sum()),
        "changed_attribute_rows": int(len(rows)),
        "hard_edges_before": hard_before,
        "hard_edges_scope": "full_body_primitive",
        "hard_edges_after": int(np.sum(np.abs(after[edges[:, 0]] - after[edges[:, 1]]).sum(1) > _JUMP)),
        "bind_shift_m": {"max": float(shift.max(initial=0.)), "p99": float(np.percentile(shift, 99)) if len(rows) else 0.},
    }
