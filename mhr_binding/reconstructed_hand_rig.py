"""Rig reconstructed open hands with finger joints that lie inside them.

The rig skeleton is the canonical MHR skeleton; its hands can sit centimetres
away from a reconstructed hand (longer reconstructed arms, different finger
spread).  Finger weights taken from those bones tear the hand apart in motion.
Per side, in the displayed (source) pose of the rigged T-pose GLB:

1. the posed MHR hand is fitted to the reconstructed hand with a similarity
   ICP, then refined with one bounded rotation per finger joint
   (articulated ICP), so every finger joint moves into the matching
   reconstructed finger;
2. under the forearm, a static pivot at the fitted wrist carries a copy of
   the wrist (so wrist rotations pivot there) and a static node with the
   rest of the similarity; the finger chains are copied below it as for MHR
   hands, each copy with a static child holding its fitted correction, which
   is the joint the skin uses;
3. reconstructed vertices from 4 cm before the fitted wrist take weights from
   the closest point of the fitted MHR hand surface (ramped in from the
   forearm, smoothed on the welded mesh), and are re-bound so the displayed
   pose is unchanged.

Geometry, UVs and materials are untouched. Derived nodes carry the MHR-hand
``extras`` marker so animation reuse copies finger channels to the copies.
"""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import trimesh
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .correspondence import _top_influences
from .export import _append_accessor, _write_glb
from .glb import read_accessor, read_glb
from .hand_fit import HAND_NODE_KEY, _SIDES, _fit_hand, _local_trs, _skin_rows, _subtree
from .skinning import blend_skin_matrices, evaluate_nodes, rebind_for_weights

RIG_KEY = "merita_reconstructed_hand_rig"
_BLEND = .04
_SAMPLES = 4000
_MAX_CORRECTION = .7
_SMOOTHING = 4
_MAX_INFLUENCES = 8


def _articulated_fit(points, weights, joints, parent, display, similarity, target, iterations=8):
    """Bounded per-joint rotations so the skinned MHR hand matches ``target``.

    ``points`` are MHR hand vertices in the displayed pose, ``weights`` their
    rows over ``joints`` (topological order, wrist first).  Joints move with
    ``similarity`` and a local correction applied after their displayed local.
    """
    inverse = {joint: np.linalg.inv(display[joint]) for joint in joints}
    local = {joint: inverse[parent[joint]] @ display[joint] for joint in joints[1:]}
    rng = np.random.default_rng(0)
    target = target[rng.choice(len(target), min(len(target), _SAMPLES), replace=False)]
    tree = cKDTree(target)

    def posed(x):
        world = {joints[0]: similarity @ display[joints[0]]}
        for index, joint in enumerate(joints[1:]):
            correction = np.eye(4)
            correction[:3, :3] = Rotation.from_rotvec(x[3 * index:3 * index + 3]).as_matrix()
            world[joint] = world[parent[joint]] @ local[joint] @ correction
        delta = np.stack([world[joint] @ inverse[joint] for joint in joints])
        return np.einsum("nij,nj->ni", np.einsum("nk,kij->nij", weights, delta), np.c_[points, np.ones(len(points))])[:, :3], world

    x = np.zeros(3 * (len(joints) - 1))
    for _ in range(iterations):
        current, _ = posed(x)
        forward = tree.query(current)[1]
        backward = cKDTree(current).query(target)[1]

        def residual(values):
            moved, _ = posed(values)
            return np.r_[(moved - target[forward]).ravel(), (moved[backward] - target).ravel()]
        x = least_squares(residual, x, bounds=(-_MAX_CORRECTION, _MAX_CORRECTION), max_nfev=15, x_scale=.1).x
    current, world = posed(x)
    corrections = {joint: x[3 * index:3 * index + 3] for index, joint in enumerate(joints[1:])}
    return world, corrections, float(np.median(tree.query(current)[0])), current


def _smooth(rows, faces, active, iterations):
    edges = np.unique(np.sort(np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]])), axis=1), axis=0)
    edges = edges[active[edges].all(1)]
    degree = np.maximum(np.bincount(edges.ravel(), minlength=len(rows)), 1)[:, None]
    rows = rows.copy()
    for _ in range(iterations):
        total = np.zeros_like(rows)
        np.add.at(total, edges[:, 0], rows[edges[:, 1]])
        np.add.at(total, edges[:, 1], rows[edges[:, 0]])
        has = np.bincount(edges.ravel(), minlength=len(rows)) > 0
        update = active & has
        rows[update] = .5 * rows[update] + .5 * total[update] / degree[update]
    return rows / rows.sum(1, keepdims=True)


def compute_reconstructed_hand_rig(rigged_path, mhr_path):
    """Fit finger rigs to the reconstructed hands of an un-animated rigged T-pose GLB."""
    document, binary = read_glb(rigged_path)
    if document.get("animations"):
        raise ValueError("Reconstructed hand rigging needs the un-animated rigged T-pose")
    mhr, mhr_binary = read_glb(mhr_path)
    mesh_nodes = [index for index, node in enumerate(document["nodes"]) if "mesh" in node]
    if len(mesh_nodes) != 1 or "skin" not in document["nodes"][mesh_nodes[0]] or len(document.get("skins", [])) != 1:
        raise ValueError("Reconstructed hand rigging requires one skinned mesh node")
    mesh = document["meshes"][document["nodes"][mesh_nodes[0]]["mesh"]]
    if any(primitive.get("targets") for primitive in mesh["primitives"]):
        raise ValueError("Reconstructed hand rigging does not support morph-target primitives")
    skin = document["skins"][0]
    joint_count = len(skin["joints"])
    names = [document["nodes"][joint].get("name") for joint in skin["joints"]]
    if names != [mhr["nodes"][joint].get("name") for joint in mhr["skins"][0]["joints"]]:
        raise ValueError("MHR hand source skeleton differs from the rig")
    ibm = read_accessor(document, binary, skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1).astype(np.float64)
    mhr_ibm = read_accessor(mhr, mhr_binary, mhr["skins"][0]["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)
    if not np.allclose(ibm, mhr_ibm, atol=1e-5, rtol=1e-5):
        raise ValueError("MHR hand source inverse binds differ from the rig")
    bind_world = np.linalg.inv(ibm)
    world, _ = evaluate_nodes(document, binary)
    display = {joint: world[node] for joint, node in enumerate(skin["joints"])}
    matrices = np.stack([display[joint] @ ibm[joint] for joint in range(joint_count)])
    parent_node = {child: index for index, node in enumerate(document["nodes"]) for child in node.get("children", [])}
    slot = {node: joint for joint, node in enumerate(skin["joints"])}
    parents = [slot.get(parent_node.get(node), -1) for node in skin["joints"]]

    dense_parts = [_skin_rows(document, binary, primitive["attributes"], joint_count) for primitive in mesh["primitives"]]
    arms = {side: _subtree(parents, elbow) for side, (_, elbow) in _SIDES.items()}
    body_index = int(np.argmax([np.isin(dense.argmax(1), list(arms["right"] | arms["left"])).sum() for dense in dense_parts]))
    body = mesh["primitives"][body_index]
    positions = read_accessor(document, binary, body["attributes"]["POSITION"]).astype(np.float64)
    faces = read_accessor(document, binary, body["indices"]).astype(np.int64).reshape(-1, 3)
    dense = dense_parts[body_index]
    shown = np.einsum("nij,nj->ni", np.einsum("nk,kij->nij", dense, matrices), np.c_[positions, np.ones(len(positions))])[:, :3]
    # UV seams duplicate positions; weights and smoothing run on the welded mesh.
    _, weld = np.unique(positions, axis=0, return_inverse=True)
    weld = weld.reshape(-1)
    representative = np.full(weld.max() + 1, len(positions))
    np.minimum.at(representative, weld, np.arange(len(positions)))
    welded_faces = weld[faces]

    mhr_primitive = mhr["meshes"][0]["primitives"][0]
    mhr_positions = read_accessor(mhr, mhr_binary, mhr_primitive["attributes"]["POSITION"]).astype(np.float64)
    mhr_faces = read_accessor(mhr, mhr_binary, mhr_primitive["indices"]).astype(np.int64).reshape(-1, 3)
    mhr_dense = _skin_rows(mhr, mhr_binary, mhr_primitive["attributes"], joint_count)
    mhr_shown = np.einsum("nij,nj->ni", np.einsum("nk,kij->nij", mhr_dense, matrices), np.c_[mhr_positions, np.ones(len(mhr_positions))])[:, :3]
    mhr_dominant = mhr_dense.argmax(1)
    dominant = dense.argmax(1)

    new_rows = dense.copy()
    changed = np.zeros(len(positions), bool)
    sides, report = [], {"schema": "merita_reconstructed_hand_rig/v1", "body_primitive": body_index, "sides": {}}
    for side, (wrist, elbow) in _SIDES.items():
        order = [wrist]
        for joint in order:
            order += [child for child, parent in enumerate(parents) if parent == joint]
        wrist_point, elbow_point = display[wrist][:3, 3], display[elbow][:3, 3]
        axis = (wrist_point - elbow_point) / np.linalg.norm(wrist_point - elbow_point)
        along = (shown - wrist_point) @ axis
        # The reconstructed arm can point well away from the MHR forearm axis; the
        # arm joint subtree alone selects it.
        on_arm = np.isin(dominant, list(arms[side]))
        mhr_hand = np.isin(mhr_dominant, order)
        mhr_along = (mhr_shown - wrist_point) @ axis
        hand_length = float(mhr_along[mhr_hand].max())
        tip = float(along[on_arm].max())
        target = shown[on_arm & (along > tip - hand_length - .01)]
        scale, rotation, translation, similarity_fit = _fit_hand(mhr_shown[mhr_hand & (mhr_along > -.01)], target)
        similarity = np.eye(4)
        similarity[:3, :3] = scale * rotation
        similarity[:3, 3] = translation
        rows = mhr_dense[mhr_hand][:, order]
        rows /= np.maximum(rows.sum(1, keepdims=True), 1e-12)
        fitted_world, corrections, articulated_fit, _ = _articulated_fit(
            mhr_shown[mhr_hand], rows, order, parents, display, similarity, target)

        # Transfer weights from the fitted MHR arm surface.
        delta = np.stack([fitted_world.get(joint, similarity @ display[joint]) @ np.linalg.inv(display[joint]) for joint in range(joint_count)])
        mhr_arm = np.isin(mhr_dominant, list(arms[side]))
        fitted_points = np.einsum("nij,nj->ni", np.einsum("nk,kij->nij", mhr_dense, delta), np.c_[mhr_shown, np.ones(len(mhr_shown))])[:, :3]
        arm_faces = mhr_faces[mhr_arm[mhr_faces].all(1)]
        fitted_wrist = fitted_world[wrist][:3, 3]
        wrist_along = float((fitted_wrist - wrist_point) @ axis)
        zone = on_arm & (along > wrist_along - _BLEND)
        welded_zone = np.zeros(weld.max() + 1, bool)
        welded_zone[weld[zone]] = True
        zone_rep = representative[np.flatnonzero(welded_zone)]
        closest, _, triangle = trimesh.proximity.closest_point(trimesh.Trimesh(fitted_points, arm_faces, process=False), shown[zone_rep])
        barycentric = trimesh.triangles.points_to_barycentric(fitted_points[arm_faces[triangle]], closest)
        transferred = np.einsum("nc,ncj->nj", np.clip(barycentric, 0, 1), mhr_dense[arm_faces[triangle]])
        forearm = dense[zone_rep].copy()
        forearm[:, parents[wrist]] += forearm[:, order].sum(1)
        forearm[:, order] = 0
        ramp = np.clip(((along[zone_rep] - wrist_along) + _BLEND) / _BLEND, 0, 1)[:, None]
        welded_rows = np.zeros((weld.max() + 1, joint_count))
        welded_rows[weld] = dense
        welded_rows[weld[zone_rep]] = (1 - ramp) * forearm + ramp * transferred / transferred.sum(1, keepdims=True)
        welded_rows = _smooth(welded_rows, welded_faces, welded_zone, _SMOOTHING)
        new_rows[zone] = welded_rows[weld[zone]]
        # The forearm short of the fitted hand must not follow the MHR wrist or fingers.
        proximal = on_arm & ~zone & (dense[:, order].sum(1) > 0)
        new_rows[proximal, parents[wrist]] += new_rows[proximal][:, order].sum(1)
        new_rows[np.ix_(proximal, order)] = 0
        changed |= zone | proximal

        surface = cKDTree(target)
        before = surface.query(np.stack([display[joint][:3, 3] for joint in order]))[0]
        after = surface.query(np.stack([fitted_world[joint][:3, 3] for joint in order]))[0]
        report["sides"][side] = {
            "similarity_fit_median_m": similarity_fit, "articulated_fit_median_m": articulated_fit, "fit_scale": scale,
            "fit_rotation_deg": float(np.degrees(Rotation.from_matrix(rotation).magnitude())),
            "fitted_wrist_shift_m": float(np.linalg.norm(fitted_wrist - wrist_point)),
            "max_correction_deg": float(np.degrees(max(np.linalg.norm(value) for value in corrections.values()))),
            "joint_to_hand_median_m": {"before": float(np.median(before)), "after": float(np.median(after))},
            "joint_to_hand_max_m": {"before": float(before.max()), "after": float(after.max())},
            "reweighted_vertices": int(zone.sum())}
        sides.append({"side": side, "wrist": wrist, "order": order, "similarity": similarity, "corrections": corrections})

    # New nodes per side: pivot (static, under the forearm, at the fitted wrist)
    # -> wrist copy (animated) -> wrist fit (static similarity, skinned) ->
    # finger copy (animated) -> finger fit (static correction, skinned).
    # Wrist rotations therefore pivot at the fitted wrist, not the MHR one.
    new_nodes, new_display, new_bind, skinned = [], [], [], {}
    base = len(document["nodes"])

    def add(node, parent, display_local, bind_local):
        index = base + len(new_nodes)
        node.setdefault("children", [])
        if parent >= base:
            new_nodes[parent - base]["children"].append(index)
            parent_display, parent_bind = new_display[parent - base], new_bind[parent - base]
        else:
            joint = slot[parent]
            parent_display, parent_bind = display[joint], bind_world[joint]
        new_nodes.append(node)
        new_display.append(parent_display @ display_local)
        new_bind.append(parent_bind @ bind_local)
        return index

    def static(name, side, matrix, key, of):
        translation, rotation, scale = _local_trs(matrix)
        return {"name": name, "translation": translation, "rotation": rotation, "scale": scale,
                "extras": {HAND_NODE_KEY: {"side": side, key: of}, RIG_KEY: True}}

    def animated_copy(joint, side):
        node = {key: copy.deepcopy(value) for key, value in document["nodes"][skin["joints"][joint]].items()
                if key in ("translation", "rotation", "scale", "matrix")}
        node.update(name=f"{names[joint]}_reconstructed_hand", extras={HAND_NODE_KEY: {"side": side, "copy_of": names[joint]}, RIG_KEY: True})
        return node

    for part in sides:
        side, wrist, similarity = part["side"], part["wrist"], part["similarity"]
        forearm = parents[wrist]
        wrist_local = np.linalg.inv(display[forearm]) @ display[wrist]
        wrist_bind_local = np.linalg.inv(bind_world[forearm]) @ bind_world[wrist]
        pivot = np.eye(4)
        pivot[:3, 3] = (np.linalg.inv(display[forearm]) @ similarity @ display[wrist])[:3, 3] - wrist_local[:3, 3]
        fit = np.linalg.inv(wrist_local) @ np.linalg.inv(pivot) @ np.linalg.inv(display[forearm]) @ similarity @ display[wrist]
        pivot_index = add(static(f"{names[wrist]}_reconstructed_hand_pivot", side, pivot, "attach_to", names[forearm]),
                          skin["joints"][forearm], pivot, pivot)
        copy_index = add(animated_copy(wrist, side), pivot_index, wrist_local, wrist_bind_local)
        holder = {wrist: add(static(f"{names[wrist]}_reconstructed_hand_fit", side, fit, "fit_of", names[wrist]), copy_index, fit, fit)}
        skinned[wrist] = holder[wrist]
        for joint in part["order"][1:]:
            correction = np.eye(4)
            correction[:3, :3] = Rotation.from_rotvec(part["corrections"][joint]).as_matrix()
            copy_index = add(animated_copy(joint, side), holder[parents[joint]],
                             np.linalg.inv(display[parents[joint]]) @ display[joint],
                             np.linalg.inv(bind_world[parents[joint]]) @ bind_world[joint])
            holder[joint] = add(static(f"{names[joint]}_reconstructed_hand_fit", side, correction, "fit_of", names[joint]),
                                copy_index, correction, correction)
            skinned[joint] = holder[joint]
    for node in new_nodes:
        if not node["children"]:
            del node["children"]
    new_joints = list(range(base, base + len(new_nodes)))

    total = joint_count + len(new_joints)
    rows = np.zeros((len(positions), total))
    rows[:, :joint_count] = new_rows
    for old, new in skinned.items():
        rows[:, joint_count + new - base] += rows[:, old]
        rows[:, old] = 0
    new_ibm = np.linalg.inv(np.asarray(new_bind))
    display_new = new_display
    all_matrices = np.concatenate((matrices, np.einsum("nij,njk->nik", np.asarray(display_new), new_ibm)))
    changed_rows = np.flatnonzero(changed)
    joints_out, weights_out = _top_influences(rows[changed_rows], _MAX_INFLUENCES)
    normals = read_accessor(document, binary, body["attributes"]["NORMAL"]).astype(np.float64)
    old_joints, old_weights = _top_influences(dense[changed_rows], _MAX_INFLUENCES)
    new_blend = blend_skin_matrices(joints_out, weights_out, all_matrices)
    rebound, _ = rebind_for_weights(positions[changed_rows], normals[changed_rows],
                                    blend_skin_matrices(old_joints, old_weights, matrices), new_blend)
    # Transported bind normals disagree with the displayed hand surface (dark
    # shading streaks in finger gaps); rebuild them from the displayed welded
    # geometry. Posed normals skin with the inverse transpose: n_bind = B^T n.
    welded_points = np.zeros((weld.max() + 1, 3))
    welded_points[weld] = shown
    triangles = welded_points[welded_faces]
    face_normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    vertex_normals = np.zeros_like(welded_points)
    for corner in range(3):
        np.add.at(vertex_normals, welded_faces[:, corner], face_normals)
    rebound_normals = np.einsum("nji,nj->ni", new_blend[:, :3, :3], vertex_normals[weld[changed_rows]])
    rebound_normals /= np.maximum(np.linalg.norm(rebound_normals, axis=1, keepdims=True), 1e-12)
    report.update(derived_joints=len(new_joints), reweighted_vertices=int(changed.sum()))
    return {"report": report, "body_primitive": body_index, "rows": changed_rows, "positions": rebound, "normals": rebound_normals,
            "joints": joints_out, "weights": weights_out, "nodes": new_nodes, "new_joints": new_joints, "ibm": new_ibm,
            "source_positions": positions}


def apply_reconstructed_hand_rig(rigged_path, rig, output_path):
    """Write ``rig`` (from :func:`compute_reconstructed_hand_rig`) into a GLB with the same bound mesh."""
    document, original_binary = read_glb(rigged_path)
    binary = bytearray(original_binary)
    skin = document["skins"][0]
    mesh = document["meshes"][next(node["mesh"] for node in document["nodes"] if "mesh" in node)]
    if any(RIG_KEY in node.get("extras", {}) for node in document["nodes"]):
        raise ValueError("Rig already carries reconstructed hand joints")
    body = mesh["primitives"][rig["body_primitive"]]
    attributes = body["attributes"]
    positions = read_accessor(document, original_binary, attributes["POSITION"]).astype(np.float64)
    if positions.shape != rig["source_positions"].shape or not np.allclose(positions, rig["source_positions"], atol=1e-6):
        raise ValueError("Reconstructed hand rig was fitted to a different bound mesh")
    normals = read_accessor(document, original_binary, attributes["NORMAL"]).astype(np.float64)
    width = 4 * sum(key in attributes for key in ("JOINTS_0", "JOINTS_1"))
    joints = np.concatenate([read_accessor(document, original_binary, attributes[key]).astype(np.int64)
                             for key in ("JOINTS_0", "JOINTS_1") if key in attributes], axis=1)
    weights = np.concatenate([read_accessor(document, original_binary, attributes[key]).astype(np.float64)
                              for key in ("WEIGHTS_0", "WEIGHTS_1") if key in attributes], axis=1)
    if width < _MAX_INFLUENCES:
        joints = np.pad(joints, ((0, 0), (0, _MAX_INFLUENCES - width)))
        weights = np.pad(weights, ((0, 0), (0, _MAX_INFLUENCES - width)))
    rows = rig["rows"]
    positions[rows], normals[rows] = rig["positions"], rig["normals"]
    joints[rows], weights[rows] = rig["joints"], rig["weights"]
    joints[weights == 0] = 0

    base = len(document["nodes"])
    nodes = copy.deepcopy(rig["nodes"])
    # Node indices in ``rig`` were assigned against the T-pose GLB.
    if rig["new_joints"][0] != base:
        raise ValueError("Reconstructed hand rig node layout differs from this GLB")
    document["nodes"].extend(nodes)
    names = [document["nodes"][joint].get("name") for joint in skin["joints"]]
    for index, node in enumerate(nodes):
        attach_to = node["extras"][HAND_NODE_KEY].get("attach_to")
        if attach_to is not None:
            document["nodes"][skin["joints"][names.index(attach_to)]].setdefault("children", []).append(base + index)
    for animation in document.get("animations", []):
        for channel in list(animation["channels"]):
            target = channel["target"].get("node")
            for index, node in enumerate(nodes):
                copied = node["extras"][HAND_NODE_KEY].get("copy_of")
                if copied is not None and skin["joints"][names.index(copied)] == target:
                    animation["channels"].append({"sampler": channel["sampler"],
                                                  "target": {"node": base + index, "path": channel["target"]["path"]}})
    ibm = read_accessor(document, original_binary, skin["inverseBindMatrices"]).reshape(-1, 4, 4)
    skin["joints"] = skin["joints"] + rig["new_joints"]
    skin["inverseBindMatrices"] = _append_accessor(
        document, binary, np.concatenate((ibm, rig["ibm"].transpose(0, 2, 1))).reshape(-1, 16).astype("<f4"), 5126, "MAT4")
    attributes["POSITION"] = _append_accessor(document, binary, positions.astype("<f4"), 5126, "VEC3", 34962, bounds=True)
    attributes["NORMAL"] = _append_accessor(document, binary, normals.astype("<f4"), 5126, "VEC3", 34962)
    joint_type, joint_dtype = (5121, "u1") if len(skin["joints"]) < 256 else (5123, "<u2")
    for index, key in enumerate(("JOINTS_0", "JOINTS_1")):
        attributes[key] = _append_accessor(document, binary, joints[:, 4 * index:4 * index + 4].astype(joint_dtype), joint_type, "VEC4", 34962)
        attributes[key.replace("JOINTS", "WEIGHTS")] = _append_accessor(
            document, binary, weights[:, 4 * index:4 * index + 4].astype("<f4"), 5126, "VEC4", 34962)
    document["buffers"][0]["byteLength"] = len(binary)
    _write_glb(Path(output_path), document, bytes(binary))
    return rig["report"]
