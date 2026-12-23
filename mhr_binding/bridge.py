from __future__ import annotations

from copy import deepcopy
from typing import Any, Mapping

import numpy as np


_LINEAR_KEYS = (
    "body_pose_params",
    "expr_params",
    "global_rot",
    "hand_pose_params",
    "mhr_model_params",
    "pred_face_keypoints_2d",
    "pred_face_keypoints_3d",
    "pred_keypoints_2d",
    "pred_keypoints_3d",
    "pred_pose_raw",
    "pred_vertices",
)

_MOTION_CAMERA_KEYS = (
    "bbox",
    "focal_length",
    "pred_cam_t",
)


def _ease(value: float, easing: str) -> float:
    if easing == "linear":
        return value
    if easing == "smoothstep":
        return value * value * (3.0 - 2.0 * value)
    if easing == "smootherstep":
        return value * value * value * (value * (value * 6.0 - 15.0) + 10.0)
    raise ValueError(f"Unsupported bridge easing: {easing}")


def _rotmat_to_quat(matrices: np.ndarray) -> np.ndarray:
    matrices = np.asarray(matrices, dtype=np.float64)
    shape = matrices.shape[:-2]
    flat = matrices.reshape(-1, 3, 3)
    quaternions = np.empty((len(flat), 4), dtype=np.float64)

    for index, matrix in enumerate(flat):
        trace = float(np.trace(matrix))
        if trace > 0.0:
            scale = np.sqrt(trace + 1.0) * 2.0
            quaternions[index] = [
                (matrix[2, 1] - matrix[1, 2]) / scale,
                (matrix[0, 2] - matrix[2, 0]) / scale,
                (matrix[1, 0] - matrix[0, 1]) / scale,
                0.25 * scale,
            ]
        else:
            axis = int(np.argmax(np.diag(matrix)))
            if axis == 0:
                scale = np.sqrt(max(0.0, 1.0 + matrix[0, 0] - matrix[1, 1] - matrix[2, 2])) * 2.0
                quaternions[index] = [
                    0.25 * scale,
                    (matrix[0, 1] + matrix[1, 0]) / scale,
                    (matrix[0, 2] + matrix[2, 0]) / scale,
                    (matrix[2, 1] - matrix[1, 2]) / scale,
                ]
            elif axis == 1:
                scale = np.sqrt(max(0.0, 1.0 + matrix[1, 1] - matrix[0, 0] - matrix[2, 2])) * 2.0
                quaternions[index] = [
                    (matrix[0, 1] + matrix[1, 0]) / scale,
                    0.25 * scale,
                    (matrix[1, 2] + matrix[2, 1]) / scale,
                    (matrix[0, 2] - matrix[2, 0]) / scale,
                ]
            else:
                scale = np.sqrt(max(0.0, 1.0 + matrix[2, 2] - matrix[0, 0] - matrix[1, 1])) * 2.0
                quaternions[index] = [
                    (matrix[0, 2] + matrix[2, 0]) / scale,
                    (matrix[1, 2] + matrix[2, 1]) / scale,
                    0.25 * scale,
                    (matrix[1, 0] - matrix[0, 1]) / scale,
                ]
        quaternions[index] /= max(np.linalg.norm(quaternions[index]), 1e-12)

    return quaternions.reshape(shape + (4,))


def _quat_to_rotmat(quaternions: np.ndarray) -> np.ndarray:
    q = np.asarray(quaternions, dtype=np.float64)
    q = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)
    x, y, z, w = np.moveaxis(q, -1, 0)
    matrices = np.empty(q.shape[:-1] + (3, 3), dtype=np.float64)
    matrices[..., 0, 0] = 1.0 - 2.0 * (y * y + z * z)
    matrices[..., 0, 1] = 2.0 * (x * y - z * w)
    matrices[..., 0, 2] = 2.0 * (x * z + y * w)
    matrices[..., 1, 0] = 2.0 * (x * y + z * w)
    matrices[..., 1, 1] = 1.0 - 2.0 * (x * x + z * z)
    matrices[..., 1, 2] = 2.0 * (y * z - x * w)
    matrices[..., 2, 0] = 2.0 * (x * z - y * w)
    matrices[..., 2, 1] = 2.0 * (y * z + x * w)
    matrices[..., 2, 2] = 1.0 - 2.0 * (x * x + y * y)
    return matrices


def _slerp(start: np.ndarray, end: np.ndarray, alpha: float) -> np.ndarray:
    start = np.asarray(start, dtype=np.float64)
    end = np.asarray(end, dtype=np.float64)
    dots = np.sum(start * end, axis=-1, keepdims=True)
    end = np.where(dots < 0.0, -end, end)
    dots = np.clip(np.abs(dots), 0.0, 1.0)
    angles = np.arccos(dots)
    sin_angles = np.sin(angles)
    linear = sin_angles < 1e-7
    start_weight = np.where(linear, 1.0 - alpha, np.sin((1.0 - alpha) * angles) / np.maximum(sin_angles, 1e-12))
    end_weight = np.where(linear, alpha, np.sin(alpha * angles) / np.maximum(sin_angles, 1e-12))
    result = start_weight * start + end_weight * end
    return result / np.maximum(np.linalg.norm(result, axis=-1, keepdims=True), 1e-12)


def _global_matrices(person: Mapping[str, Any]) -> np.ndarray:
    rotations = np.asarray(person["pred_global_rots"], dtype=np.float64)
    joints = np.asarray(person["pred_joint_coords"], dtype=np.float64).copy()
    joints[..., 1:] *= -1.0
    matrices = np.broadcast_to(np.eye(4), rotations.shape[:-2] + (4, 4)).copy()
    matrices[..., :3, :3] = rotations
    matrices[..., :3, 3] = joints
    return matrices


def _local_matrices(globals_: np.ndarray, parents: np.ndarray) -> np.ndarray:
    locals_ = np.empty_like(globals_)
    for joint, parent in enumerate(parents):
        if 0 <= parent < len(parents) and parent != joint:
            locals_[joint] = np.linalg.inv(globals_[parent]) @ globals_[joint]
        else:
            locals_[joint] = globals_[joint]
    return locals_


def _compose_globals(locals_: np.ndarray, parents: np.ndarray) -> np.ndarray:
    globals_ = np.empty_like(locals_)
    remaining = set(range(len(parents)))
    while remaining:
        progressed = False
        for joint in tuple(remaining):
            parent = int(parents[joint])
            if parent < 0 or parent == joint:
                globals_[joint] = locals_[joint]
            elif parent not in remaining:
                globals_[joint] = globals_[parent] @ locals_[joint]
            else:
                continue
            remaining.remove(joint)
            progressed = True
        if not progressed:
            raise ValueError("MHR joint hierarchy contains a cycle")
    return globals_


def _interpolate_skeleton(start: Mapping[str, Any], end: Mapping[str, Any], parents: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray]:
    start_local = _local_matrices(_global_matrices(start), parents)
    end_local = _local_matrices(_global_matrices(end), parents)
    start_quat = _rotmat_to_quat(start_local[..., :3, :3])
    end_quat = _rotmat_to_quat(end_local[..., :3, :3])

    local = np.broadcast_to(np.eye(4), start_local.shape).copy()
    local[..., :3, :3] = _quat_to_rotmat(_slerp(start_quat, end_quat, alpha))
    local[..., :3, 3] = (1.0 - alpha) * start_local[..., :3, 3] + alpha * end_local[..., :3, 3]
    global_ = _compose_globals(local, parents)
    joints = global_[..., :3, 3].copy()
    joints[..., 1:] *= -1.0
    return global_[..., :3, :3].astype(np.float32), joints.astype(np.float32)


def _interpolate_array(start: Any, end: Any, alpha: float) -> Any:
    start_array = np.asarray(start)
    end_array = np.asarray(end)
    if start_array.shape != end_array.shape or not np.issubdtype(start_array.dtype, np.number):
        return deepcopy(start if alpha < 0.5 else end)
    dtype = np.result_type(start_array.dtype, end_array.dtype)
    return ((1.0 - alpha) * start_array + alpha * end_array).astype(dtype, copy=False)


def _interpolate_person(start: Mapping[str, Any], end: Mapping[str, Any], parents: np.ndarray, alpha: float) -> dict[str, Any]:
    person = deepcopy(start)
    rotations, joints = _interpolate_skeleton(start, end, parents, alpha)
    person["pred_global_rots"] = rotations
    person["pred_joint_coords"] = joints

    for key in _LINEAR_KEYS:
        if key in start and key in end:
            person[key] = _interpolate_array(start[key], end[key], alpha)
    for key in ("shape_params", "scale_params"):
        if key in start:
            person[key] = deepcopy(start[key])
    for key in _MOTION_CAMERA_KEYS:
        if key in end:
            person[key] = deepcopy(end[key])
    return person


def _hold_person(start: Mapping[str, Any], first_motion: Mapping[str, Any]) -> dict[str, Any]:
    person = deepcopy(start)
    for key in _MOTION_CAMERA_KEYS:
        if key in first_motion:
            person[key] = deepcopy(first_motion[key])
    return person


def _selected_people(pose_data: Mapping[str, Any], person_index: int, label: str) -> list[Mapping[str, Any]]:
    frames = pose_data.get("frames", [])
    if not frames:
        raise ValueError(f"{label} pose data has no frames")
    people = []
    for frame_index, frame in enumerate(frames):
        if person_index >= len(frame):
            raise ValueError(f"{label} frame {frame_index} has no person at index {person_index}")
        people.append(frame[person_index])
    return people


def _validate_identity(start: Mapping[str, Any], end: Mapping[str, Any]) -> None:
    for key in ("shape_params", "scale_params"):
        if key not in start or key not in end:
            continue
        start_array = np.asarray(start[key], dtype=np.float64)
        end_array = np.asarray(end[key], dtype=np.float64)
        if start_array.shape != end_array.shape or not np.allclose(start_array, end_array, atol=1e-4, rtol=1e-4):
            raise ValueError(
                f"T-pose and motion {key} differ. Apply the detected BodyMOD shape to the motion before bridging."
            )


def bridge_t_pose_to_motion(
    t_pose_data: Mapping[str, Any],
    motion_pose_data: Mapping[str, Any],
    parents: np.ndarray,
    hold_frames: int = 12,
    bridge_frames: int = 24,
    easing: str = "smootherstep",
    person_index: int = 0,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Prepend a hierarchy-preserving T-pose transition to MHR motion data."""
    hold_frames = int(hold_frames)
    bridge_frames = int(bridge_frames)
    person_index = int(person_index)
    if hold_frames < 1:
        raise ValueError("hold_frames must be at least 1")
    if bridge_frames < 1:
        raise ValueError("bridge_frames must be at least 1")

    t_people = _selected_people(t_pose_data, person_index, "T-pose")
    motion_people = _selected_people(motion_pose_data, person_index, "Motion")
    start = t_people[0]
    first_motion = motion_people[0]
    parents = np.asarray(parents, dtype=np.int64)
    joint_count = np.asarray(start["pred_global_rots"]).shape[0]
    if parents.shape != (joint_count,):
        raise ValueError(f"Expected {joint_count} MHR parents, got shape {parents.shape}")
    if np.asarray(first_motion["pred_global_rots"]).shape[0] != joint_count:
        raise ValueError("T-pose and motion use different MHR joint counts")
    for motion_person in motion_people:
        _validate_identity(start, motion_person)

    motion = deepcopy(motion_people)  # in one go: tracking masks are views of one array for the whole clip, which every copy of its own would duplicate
    frames = [[_hold_person(start, first_motion)] for _ in range(hold_frames)]
    for frame_index in range(1, bridge_frames + 1):
        if frame_index == bridge_frames:
            person = motion[0]
        else:
            alpha = _ease(frame_index / bridge_frames, easing)
            person = _interpolate_person(start, first_motion, parents, alpha)
        frames.append([person])
    frames.extend([[person] for person in motion[1:]])

    bridged = deepcopy({key: value for key, value in motion_pose_data.items() if key != "frames"})
    bridged["frames"] = frames
    bridged["merita_bridge"] = {
        "hold_frames": hold_frames,
        "bridge_frames": bridge_frames,
        "first_motion_frame": hold_frames + bridge_frames - 1,
        "source_motion_frames": len(motion_people),
    }
    t_pose_clip = deepcopy(dict(t_pose_data))
    t_pose_clip["frames"] = [[deepcopy(start)]]
    return bridged, t_pose_clip
