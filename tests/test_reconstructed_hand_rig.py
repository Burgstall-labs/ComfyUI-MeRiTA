import numpy as np
import pytest

from mhr_binding.glb import read_accessor, read_glb
from mhr_binding.hand_fit import HAND_NODE_KEY
from mhr_binding.reconstructed_hand_rig import RIG_KEY, apply_reconstructed_hand_rig, compute_reconstructed_hand_rig
from mhr_binding.skinning import blend_skin_matrices, evaluate_nodes
from mhr_binding.validation import validate_bound_glb
from rig_fixture import _write


def _skinned_normals(path):
    document, binary = read_glb(path)
    skin = document["skins"][0]
    ibm = read_accessor(document, binary, skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)
    world, _ = evaluate_nodes(document, binary)
    matrices = np.stack([world[node] @ ibm[index] for index, node in enumerate(skin["joints"])])
    attributes = document["meshes"][0]["primitives"][0]["attributes"]
    joints = np.concatenate([read_accessor(document, binary, attributes[key]).astype(int)
                             for key in ("JOINTS_0", "JOINTS_1") if key in attributes], 1)
    weights = np.concatenate([read_accessor(document, binary, attributes[key]).astype(float)
                              for key in ("WEIGHTS_0", "WEIGHTS_1") if key in attributes], 1)
    blended = blend_skin_matrices(joints, weights / weights.sum(1, keepdims=True), matrices)[:, :3, :3]
    normals = np.einsum("nij,nj->ni", np.linalg.inv(blended).transpose(0, 2, 1), read_accessor(document, binary, attributes["NORMAL"]))
    return normals / np.linalg.norm(normals, axis=1, keepdims=True)


def _skinned(path, seconds=None):
    document, binary = read_glb(path)
    skin = document["skins"][0]
    ibm = read_accessor(document, binary, skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)
    world, _ = evaluate_nodes(document, binary, None if seconds is None else 0, seconds)
    matrices = np.stack([world[node] @ ibm[index] for index, node in enumerate(skin["joints"])])
    attributes = document["meshes"][0]["primitives"][0]["attributes"]
    joints = np.concatenate([read_accessor(document, binary, attributes[key]).astype(int)
                             for key in ("JOINTS_0", "JOINTS_1") if key in attributes], 1)
    weights = np.concatenate([read_accessor(document, binary, attributes[key]).astype(float)
                              for key in ("WEIGHTS_0", "WEIGHTS_1") if key in attributes], 1)
    positions = read_accessor(document, binary, attributes["POSITION"]).astype(float)
    blended = blend_skin_matrices(joints, weights / weights.sum(1, keepdims=True), matrices)
    return np.einsum("nij,nj->ni", blended, np.c_[positions, np.ones(len(positions))])[:, :3], document


def test_rig_moves_finger_joints_into_a_longer_reconstructed_hand_and_keeps_the_pose(tmp_path):
    rig_path, animated_path, mhr_path = tmp_path / "rig.glb", tmp_path / "animated.glb", tmp_path / "mhr.glb"
    _write(rig_path, .03, textured=False, shift=.08)
    _write(animated_path, .03, textured=False, animated=True, shift=.08)
    _write(mhr_path, .026, textured=False)
    rig = compute_reconstructed_hand_rig(rig_path, mhr_path)
    for side in ("right", "left"):
        report = rig["report"]["sides"][side]
        # Joints lie on the tube axis, one radius (.03) from the surface, once fitted.
        assert report["joint_to_hand_median_m"]["after"] < .032 < report["joint_to_hand_median_m"]["before"] - .02
        assert report["fitted_wrist_shift_m"] == pytest.approx(.07, abs=.015)

    rigged, animated = tmp_path / "rigged.glb", tmp_path / "rigged_animated.glb"
    apply_reconstructed_hand_rig(rig_path, rig, rigged)
    apply_reconstructed_hand_rig(animated_path, rig, animated)
    assert validate_bound_glb(rigged)["valid"] and validate_bound_glb(animated)["valid"]
    before, _ = _skinned(rig_path)
    after, document = _skinned(rigged)
    assert np.abs(after - before).max() < 1e-5
    # Displayed hand normals are rebuilt from the displayed surface and stay outward.
    shown_normals = _skinned_normals(rigged)
    radial = after.copy()
    radial[:, 0] = 0
    radial[:, 1] -= 1.
    hand = np.abs(after[:, 0]) > .66
    assert (np.einsum("ij,ij->i", shown_normals[hand], radial[hand] / np.linalg.norm(radial[hand], axis=1, keepdims=True)) > .9).all()
    derived = [node for node in document["nodes"] if RIG_KEY in node.get("extras", {})]
    assert all(HAND_NODE_KEY in node["extras"] for node in derived)
    roles = sorted((key, value) for node in derived for key, value in node["extras"][HAND_NODE_KEY].items() if key != "side")
    assert roles == sorted([("attach_to", "bone_040"), ("attach_to", "bone_076")] +
                           [(key, f"bone_{joint:03d}") for joint in (42, 43, 78, 79) for key in ("copy_of", "fit_of")])

    original, _ = read_glb(animated_path)
    rigged_document, _ = read_glb(animated)
    copies = {document["nodes"].index(node) for node in derived if "copy_of" in node["extras"][HAND_NODE_KEY]}
    added = rigged_document["animations"][0]["channels"][len(original["animations"][0]["channels"]):]
    assert {channel["target"]["node"] for channel in added} == {index for index in copies if document["nodes"][index]["name"].startswith(("bone_042", "bone_043"))}
    with pytest.raises(ValueError, match="already carries"):
        apply_reconstructed_hand_rig(rigged, rig, tmp_path / "twice.glb")


def test_rig_bends_the_reconstructed_hand_at_the_fitted_wrist(tmp_path):
    rig_path, animated_path, mhr_path = tmp_path / "rig.glb", tmp_path / "animated.glb", tmp_path / "mhr.glb"
    _write(rig_path, .03, textured=False, shift=.08)
    _write(animated_path, .03, textured=False, animated=True, shift=.08)
    _write(mhr_path, .026, textured=False)
    rig = compute_reconstructed_hand_rig(rig_path, mhr_path)
    rigged = tmp_path / "rigged_animated.glb"
    apply_reconstructed_hand_rig(animated_path, rig, rigged)
    rest, _ = _skinned(animated_path, 0.)
    bent, _ = _skinned(rigged, 1.)
    unrigged, _ = _skinned(animated_path, 1.)
    # Just past the fitted wrist (x ~ .63) the hand pivots there, not at the skeleton wrist (x = .55).
    near = (rest[:, 0] < -.635) & (rest[:, 0] > -.645)
    moved, moved_unrigged = (np.linalg.norm(points[near] - rest[near], axis=1).max() for points in (bent, unrigged))
    assert moved < .035 and moved < .6 * moved_unrigged
