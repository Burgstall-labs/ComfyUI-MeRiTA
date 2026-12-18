import numpy as np
import pytest
from scipy.spatial.transform import Rotation
import trimesh

from mhr_binding.rest_arm_fit import ARMS, fit_rest_arms

UPPER, FOREARM, HAND = .28, .25, .18


def _flip(points):
    return np.asarray(points) * (1., -1., -1.)


def _parents():
    parents = np.zeros(127, dtype=int)
    parents[0] = -1
    for shoulder, elbow, wrist in ARMS:
        parents[elbow], parents[wrist] = shoulder, elbow
    return parents


def _arm(side, flexion, twist=0.):
    """Joints and rotations of one arm out to the side; flexion brings the hand forward (+z)."""
    hinge = np.array([0., -side, 0.])
    shoulder = np.array([side * .18, 1.4, 0.])
    bend = Rotation.from_rotvec(np.radians(flexion) * hinge)
    elbow = shoulder + (side * UPPER, 0., 0.)
    wrist = elbow + bend.apply((side * FOREARM, 0., 0.))
    return shoulder, elbow, wrist, hinge, bend


def _tube(side, flexion, radius=.035):
    """An arm surface with its elbow at the joint: (vertices, faces, group) with group 0 upper arm, 1 forearm, 2 hand."""
    shoulder, elbow, _, _, bend = _arm(side, flexion)
    xs, angles = np.arange(0., UPPER + FOREARM + HAND, .01), np.linspace(0, 2 * np.pi, 16, endpoint=False)
    vertices, faces, group = [], [], []
    for i, x in enumerate(xs):
        ring = np.stack([np.zeros(16), radius * np.cos(angles), radius * np.sin(angles)], 1)
        center = shoulder + (side * x, 0., 0.) if x < UPPER else elbow + bend.apply((side * (x - UPPER), 0., 0.))
        vertices.extend(center + (ring if x < UPPER else bend.apply(ring)))
        group += [0 if x < UPPER else 1 if x < UPPER + FOREARM else 2] * 16
        if i:
            a, b = (i - 1) * 16, i * 16
            for k in range(16):
                n = (k + 1) % 16
                faces += [[a + k, a + n, b + k], [a + n, b + n, b + k]]
    return np.array(vertices), np.array(faces), np.array(group)


def _rig(flexion):
    """(pose data, MHR vertices, joint indices, weights) of a body that is only two arms."""
    rotations, joints = np.tile(np.eye(3), (127, 1, 1)), np.zeros((127, 3))
    vertices, indices = [], []
    for side, (shoulder, elbow, wrist) in zip((-1., 1.), ARMS):
        s, e, w, hinge, bend = _arm(side, flexion)
        frame = np.stack([(side, 0., 0.), np.cross(hinge, (side, 0., 0.)), hinge], 1)
        rotations[shoulder], rotations[elbow], rotations[wrist] = frame, bend.as_matrix() @ frame, bend.as_matrix() @ frame
        joints[shoulder], joints[elbow], joints[wrist] = s, e, w
        v, _, group = _tube(side, flexion)
        vertices.append(v)
        indices.append(np.array([shoulder, elbow, wrist])[group])
    vertices = np.concatenate(vertices)
    pose = {"frames": [[{"pred_global_rots": rotations, "pred_joint_coords": _flip(joints), "pred_vertices": _flip(vertices)}]], "faces": None}
    return pose, vertices, np.concatenate(indices)[:, None], np.ones((len(vertices), 1))


def _character(flexion):
    left, right = _tube(-1., flexion), _tube(1., flexion)
    return np.concatenate([left[0], right[0]]), np.concatenate([left[1], right[1] + len(left[0])])


def _flexion(person):
    joints = _flip(person["pred_joint_coords"])
    out = []
    for shoulder, elbow, wrist in ARMS:
        u, f = joints[elbow] - joints[shoulder], joints[wrist] - joints[elbow]
        out.append(np.degrees(np.arccos(np.clip(u @ f / np.linalg.norm(u) / np.linalg.norm(f), -1, 1))))
    return np.array(out)


def test_a_bent_rest_fit_is_straightened_onto_a_straight_arm():
    pose, vertices, indices, weights = _rig(20.)
    before = pose["frames"][0][0]["pred_joint_coords"].copy()

    fitted, report = fit_rest_arms(pose, *_character(0.), vertices, indices, weights, _parents())

    person = fitted["frames"][0][0]
    assert _flexion(person).max() < 2.
    joints = _flip(person["pred_joint_coords"])
    for (shoulder, elbow, wrist), side in zip(ARMS, (-1., 1.)):
        assert np.linalg.norm((joints[wrist] - (0., 1.4, 0.))[1:]) < .005
        rotation = person["pred_global_rots"][elbow]
        np.testing.assert_allclose(rotation @ rotation.T, np.eye(3), atol=1e-9)
        np.testing.assert_allclose(np.linalg.norm(joints[wrist] - joints[elbow]), FOREARM, atol=1e-9)
        # the forearm turns only about the hinge: no twist is invented
        np.testing.assert_allclose(rotation[:, 2], person["pred_global_rots"][shoulder][:, 2], atol=1e-6)
    moved = _flip(person["pred_vertices"])
    assert trimesh.proximity.closest_point(trimesh.Trimesh(*_character(0.), process=False), moved)[1].max() < .012
    assert all(arm["status"] == "fitted" for arm in report["arms"].values())
    np.testing.assert_array_equal(pose["frames"][0][0]["pred_joint_coords"], before)


@pytest.mark.parametrize("flexion", [2., 40.])
def test_arms_that_already_agree_are_left_alone(flexion):
    pose, vertices, indices, weights = _rig(flexion)

    fitted, report = fit_rest_arms(pose, *_character(flexion), vertices, indices, weights, _parents())

    assert all(arm["status"] == "kept" for arm in report["arms"].values())
    for key in ("pred_global_rots", "pred_joint_coords", "pred_vertices"):
        np.testing.assert_array_equal(fitted["frames"][0][0][key], pose["frames"][0][0][key])


def test_a_bent_character_keeps_its_bend():
    pose, vertices, indices, weights = _rig(20.)

    fitted, _ = fit_rest_arms(pose, *_character(40.), vertices, indices, weights, _parents())

    np.testing.assert_allclose(_flexion(fitted["frames"][0][0]), 40., atol=3.)


def test_the_elbow_is_never_bent_backwards():
    pose, vertices, indices, weights = _rig(10.)

    fitted, _ = fit_rest_arms(pose, *_character(-15.), vertices, indices, weights, _parents())

    person = fitted["frames"][0][0]
    joints = _flip(person["pred_joint_coords"])
    for shoulder, elbow, wrist in ARMS:
        hinge = person["pred_global_rots"][shoulder][:, 2]
        assert np.cross(joints[elbow] - joints[shoulder], joints[wrist] - joints[elbow]) @ hinge > -1e-6


def test_a_character_without_visible_forearms_is_left_alone():
    pose, vertices, indices, weights = _rig(20.)
    stub, faces = _character(0.)
    keep = np.abs(stub[:, 0]) < .4
    index = np.cumsum(keep) - 1
    faces = index[faces[keep[faces].all(1)]]

    fitted, report = fit_rest_arms(pose, stub[keep], faces, vertices, indices, weights, _parents())

    assert all(arm["status"] == "kept" and "forearm" in arm["reason"] for arm in report["arms"].values())
    np.testing.assert_array_equal(fitted["frames"][0][0]["pred_joint_coords"], pose["frames"][0][0]["pred_joint_coords"])
