import numpy as np
import pytest

from mhr_binding.bridge import bridge_t_pose_to_motion


def rotation_z(degrees):
    angle = np.radians(degrees)
    return np.array([
        [np.cos(angle), -np.sin(angle), 0.0],
        [np.sin(angle), np.cos(angle), 0.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float32)


def person(root_rotation, child_rotation, child_position, shape=0.0):
    return {
        "pred_global_rots": np.stack([root_rotation, child_rotation]),
        "pred_joint_coords": np.array([[0.0, 0.0, 0.0], child_position], dtype=np.float32),
        "pred_vertices": np.zeros((3, 3), dtype=np.float32),
        "shape_params": np.array([shape], dtype=np.float32),
        "scale_params": np.zeros(2, dtype=np.float32),
        "pred_cam_t": np.array([0.0, 0.0, 4.0], dtype=np.float32),
        "focal_length": np.array([1000.0], dtype=np.float32),
        "expr_params": np.zeros(2, dtype=np.float32),
    }


def pose_data(people):
    return {
        "frames": [[item] for item in people],
        "faces": np.array([[0, 1, 2]], dtype=np.int32),
        "image_size": (1024, 1024),
    }


def test_bridge_preserves_hierarchy_and_reaches_motion_exactly():
    identity = np.eye(3, dtype=np.float32)
    start = person(identity, identity, [1.0, 0.0, 0.0])
    end_root = rotation_z(90.0)
    end = person(end_root, end_root, [0.0, -1.0, 0.0])
    motion_second = person(end_root, end_root, [0.0, -1.0, 0.0])

    bridged, t_pose = bridge_t_pose_to_motion(
        pose_data([start]),
        pose_data([end, motion_second]),
        parents=np.array([-1, 0]),
        hold_frames=1,
        bridge_frames=2,
        easing="linear",
    )

    assert len(bridged["frames"]) == 4
    assert bridged["merita_bridge"] == {
        "hold_frames": 1,
        "bridge_frames": 2,
        "first_motion_frame": 2,
        "source_motion_frames": 2,
    }
    np.testing.assert_array_equal(bridged["frames"][0][0]["pred_global_rots"], start["pred_global_rots"])
    np.testing.assert_array_equal(bridged["frames"][0][0]["pred_joint_coords"], start["pred_joint_coords"])
    midpoint = bridged["frames"][1][0]
    np.testing.assert_allclose(np.linalg.norm(midpoint["pred_joint_coords"][1]), 1.0, atol=1e-6)
    np.testing.assert_allclose(bridged["frames"][2][0]["pred_global_rots"], end["pred_global_rots"])
    np.testing.assert_allclose(bridged["frames"][2][0]["pred_joint_coords"], end["pred_joint_coords"])
    np.testing.assert_allclose(bridged["frames"][3][0]["pred_joint_coords"], motion_second["pred_joint_coords"])
    assert len(t_pose["frames"]) == 1
    np.testing.assert_allclose(t_pose["frames"][0][0]["pred_global_rots"], start["pred_global_rots"])


def test_bridge_keeps_motion_camera_during_transition():
    identity = np.eye(3, dtype=np.float32)
    start = person(identity, identity, [1.0, 0.0, 0.0])
    end = person(identity, identity, [1.0, 0.0, 0.0])
    start["pred_cam_t"] = np.array([4.0, 5.0, 6.0], dtype=np.float32)
    end["pred_cam_t"] = np.array([1.0, 2.0, 3.0], dtype=np.float32)

    bridged, _ = bridge_t_pose_to_motion(
        pose_data([start]), pose_data([end]), np.array([-1, 0]), hold_frames=2, bridge_frames=3,
    )

    for frame in bridged["frames"]:
        np.testing.assert_array_equal(frame[0]["pred_cam_t"], end["pred_cam_t"])


def test_bridge_rejects_unshaped_motion():
    identity = np.eye(3, dtype=np.float32)
    start = person(identity, identity, [1.0, 0.0, 0.0], shape=1.0)
    end = person(identity, identity, [1.0, 0.0, 0.0], shape=2.0)

    with pytest.raises(ValueError, match="Apply the detected BodyMOD shape"):
        bridge_t_pose_to_motion(pose_data([start]), pose_data([end]), np.array([-1, 0]))


def test_bridge_does_not_multiply_the_tracking_masks():
    """SAM 3D Body hands out the masks of a tracked person as views of one array for the whole clip, and copying a view copies all of it."""
    torch = pytest.importorskip("torch")
    identity = np.eye(3, dtype=np.float32)
    masks = torch.arange(6, dtype=torch.uint8).reshape(6, 1, 1).repeat(1, 4, 5)
    people = [{**person(identity, identity, [1.0, 0.0, 0.0]), "mask": masks[i]} for i in range(6)]
    bridged, _ = bridge_t_pose_to_motion(pose_data([person(identity, identity, [1.0, 0.0, 0.0])]), pose_data(people), parents=np.array([-1, 0]), hold_frames=1, bridge_frames=2)
    copies = [frame[0]["mask"] for frame in bridged["frames"][2:]]
    assert [int(m[0, 0]) for m in copies] == list(range(6))
    owners = {m.untyped_storage().data_ptr() for m in copies}
    assert len(owners) == 1 and masks.untyped_storage().data_ptr() not in owners
