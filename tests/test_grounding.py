from copy import deepcopy

import numpy as np

from mhr_binding.grounding import (
    GROUNDING_METADATA_KEY,
    ROOT_TRANSLATION_KEY,
    prepare_pose_data_for_root_export,
    solve_ground_motion,
)


def _flip(values):
    result = np.asarray(values, dtype=np.float32).copy()
    result[..., 1:] *= -1.0
    return result


def _walking_pose(frame_count=84, first_motion_frame=5, camera_scale=1.0):
    frames = []
    anchors = [-0.12, 0.12]
    previous_contacts = [False, False]
    for frame_index in range(frame_count):
        root_x = max(0.0, (frame_index - first_motion_frame) * 0.006)
        phase = max(0, frame_index - first_motion_frame) % 24
        contacts = [phase < 15 or phase >= 23, phase >= 11]
        vertices = []
        joints = np.zeros((15, 3), dtype=np.float32)
        for side, side_x in enumerate((-0.12, 0.12)):
            if frame_index == 0 or (contacts[side] and (frame_index == first_motion_frame or not previous_contacts[side])):
                anchors[side] = root_x + side_x
            x = anchors[side] - root_x if contacts[side] else side_x
            y = 0.0 if contacts[side] else 0.1 * np.sin(np.pi * (phase % 12) / 12) + 0.03
            joints[13 + side] = (x, y + 0.06, 0.0)
            for across in range(6):
                for forward in range(5):
                    vertices.append((x + (across - 2.5) * 0.012, y, (forward - 2) * 0.025))
        previous_contacts = contacts
        vertices.extend((0.0, y, 0.0) for y in np.linspace(0.15, 1.8, 30))
        person = {
            "pred_global_rots": np.repeat(np.eye(3, dtype=np.float32)[None], 15, axis=0),
            "pred_joint_coords": _flip(joints),
            "pred_vertices": _flip(vertices),
            "pred_cam_t": _flip((root_x * camera_scale, 0.0, 0.0)),
        }
        frames.append([person])
    return {
        "frames": frames,
        "merita_bridge": {"first_motion_frame": first_motion_frame},
    }


def test_safe_auto_recovers_root_travel_and_reduces_foot_sliding():
    pose = _walking_pose()
    original = deepcopy(pose)

    grounded, report = solve_ground_motion(pose, fps=24.0)

    assert report["status"] == "accepted"
    assert report["candidate_metrics"]["planted_foot_speed_p95_m_s"] < report["baseline_metrics"]["planted_foot_speed_p95_m_s"] * 0.5
    assert report["candidate_metrics"]["max_penetration_m"] <= 0.001
    assert grounded["frames"][-1][0][ROOT_TRANSLATION_KEY][0] > 0.4
    for before, after in zip(original["frames"], grounded["frames"]):
        np.testing.assert_array_equal(before[0]["pred_global_rots"], after[0]["pred_global_rots"])
        np.testing.assert_array_equal(before[0]["pred_joint_coords"], after[0]["pred_joint_coords"])


def test_bridge_prefix_stays_locked_and_report_is_embedded():
    pose = _walking_pose(first_motion_frame=7)

    grounded, report = solve_ground_motion(pose, fps=24.0)

    assert grounded[GROUNDING_METADATA_KEY] == report
    for frame in grounded["frames"][:8]:
        np.testing.assert_array_equal(frame[0][ROOT_TRANSLATION_KEY], np.zeros(3, dtype=np.float32))


def test_safe_auto_rolls_back_an_implausible_camera_only_candidate():
    pose = _walking_pose(camera_scale=20.0)

    grounded, report = solve_ground_motion(
        pose,
        fps=24.0,
        contact_lock="off",
    )

    assert report["status"] == "rolled_back"
    assert all(ROOT_TRANSLATION_KEY not in frame[0] for frame in grounded["frames"])


def test_export_adapter_replaces_camera_track_without_mutating_input():
    pose = _walking_pose(frame_count=10)
    pose["frames"][8][0][ROOT_TRANSLATION_KEY] = np.array([1.0, 2.0, 3.0], dtype=np.float32)

    exported, applied = prepare_pose_data_for_root_export(pose)

    assert applied
    np.testing.assert_array_equal(exported["frames"][8][0]["pred_cam_t"], [1.0, -2.0, -3.0])
    np.testing.assert_array_equal(exported["frames"][0][0]["pred_cam_t"], np.zeros(3, dtype=np.float32))
    np.testing.assert_array_equal(pose["frames"][8][0]["pred_cam_t"], _flip((0.018, 0.0, 0.0)))
