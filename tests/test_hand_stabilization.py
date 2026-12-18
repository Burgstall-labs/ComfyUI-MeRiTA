from copy import deepcopy

import numpy as np

from mhr_binding.bridge import _compose_globals
from mhr_binding.hand_stabilization import HAND_STABILIZATION_METADATA_KEY, _PRESETS, stabilize_hand_motion


def _parents():
    parents = np.full(80, -1, dtype=np.int64)
    parents[42] = 0
    parents[43] = 42
    parents[44] = 43
    parents[78] = 0
    parents[79] = 78
    return parents


def _rotation_z(degrees):
    angle = np.radians(degrees)
    cosine = np.cos(angle)
    sine = np.sin(angle)
    return np.array([
        [cosine, -sine, 0.0],
        [sine, cosine, 0.0],
        [0.0, 0.0, 1.0],
    ])


def _pose(angles, translation_spike_frame=None, first_motion_frame=-1):
    parents = _parents()
    frames = []
    for frame_index, angle in enumerate(angles):
        local = np.broadcast_to(np.eye(4), (len(parents), 4, 4)).copy()
        local[42, 0, 3] = 0.2
        local[43, 0, 3] = 0.03 if frame_index == translation_spike_frame else 0.01
        local[44, 0, 3] = 0.01
        local[78, 0, 3] = -0.2
        local[79, 0, 3] = -0.01
        local[43, :3, :3] = _rotation_z(angle)
        globals_ = _compose_globals(local, parents)
        joints = globals_[..., :3, 3].copy()
        joints[..., 1:] *= -1.0
        frames.append([{
            "pred_global_rots": globals_[..., :3, :3].astype(np.float32),
            "pred_joint_coords": joints.astype(np.float32),
        }])
    return {
        "frames": frames,
        "merita_bridge": {"first_motion_frame": first_motion_frame},
    }


def test_safe_auto_repairs_isolated_finger_spike_and_preserves_body():
    pose = _pose([0, 0, 0, 0, 100, 0, 0, 0, 0], translation_spike_frame=4, first_motion_frame=1)
    original = deepcopy(pose)

    stabilized, report = stabilize_hand_motion(pose, _parents())

    assert report["status"] == "accepted"
    assert report["rotation_spike_count"] == 1
    assert report["translation_spike_count"] == 1
    assert report["affected_frames"] == [4]
    assert report["corrected_joints"] == [43]
    assert report["affected_joints"] == [43, 44]
    assert report["candidate_metrics"]["max_angular_step_deg"] < report["baseline_metrics"]["max_angular_step_deg"] * 0.3
    assert report["candidate_metrics"]["max_translation_step_m"] < report["baseline_metrics"]["max_translation_step_m"] * 0.3
    assert stabilized[HAND_STABILIZATION_METADATA_KEY] == report
    for frame_index in range(len(pose["frames"])):
        np.testing.assert_array_equal(
            stabilized["frames"][frame_index][0]["pred_global_rots"][10],
            original["frames"][frame_index][0]["pred_global_rots"][10],
        )
        np.testing.assert_array_equal(
            stabilized["frames"][frame_index][0]["pred_joint_coords"][10],
            original["frames"][frame_index][0]["pred_joint_coords"][10],
        )
    for frame_index in range(2):
        np.testing.assert_array_equal(stabilized["frames"][frame_index][0]["pred_global_rots"], original["frames"][frame_index][0]["pred_global_rots"])
        np.testing.assert_array_equal(stabilized["frames"][frame_index][0]["pred_joint_coords"], original["frames"][frame_index][0]["pred_joint_coords"])
    np.testing.assert_array_equal(stabilized["frames"][4][0]["pred_global_rots"][79], original["frames"][4][0]["pred_global_rots"][79])
    np.testing.assert_array_equal(stabilized["frames"][4][0]["pred_joint_coords"][79], original["frames"][4][0]["pred_joint_coords"][79])


def test_safe_auto_keeps_fast_continuous_finger_motion():
    pose = _pose([0, 20, 40, 60, 80, 100, 120, 140, 160])

    stabilized, report = stabilize_hand_motion(pose, _parents())

    assert report["status"] == "no_spikes"
    assert report["rotation_spike_count"] == 0
    for before, after in zip(pose["frames"], stabilized["frames"]):
        np.testing.assert_array_equal(before[0]["pred_global_rots"], after[0]["pred_global_rots"])
        np.testing.assert_array_equal(before[0]["pred_joint_coords"], after[0]["pred_joint_coords"])


def test_off_returns_the_baseline_without_copying():
    pose = _pose([0, 100, 0])

    stabilized, report = stabilize_hand_motion(pose, _parents(), preset="off")

    assert stabilized is pose
    assert report["status"] == "off"


def test_safe_auto_rolls_back_when_motion_gate_fails(monkeypatch):
    pose = _pose([0, 0, 0, 0, 100, 0, 0, 0, 0])
    settings = dict(_PRESETS["safe_auto"])
    settings["max_motion_ratio"] = 0.0
    monkeypatch.setitem(_PRESETS, "safe_auto", settings)

    stabilized, report = stabilize_hand_motion(pose, _parents())

    assert report["status"] == "rolled_back"
    assert report["acceptance_decision"] == "baseline"
    for before, after in zip(pose["frames"], stabilized["frames"]):
        np.testing.assert_array_equal(before[0]["pred_global_rots"], after[0]["pred_global_rots"])
        np.testing.assert_array_equal(before[0]["pred_joint_coords"], after[0]["pred_joint_coords"])
