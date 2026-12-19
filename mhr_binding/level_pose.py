"""Level a fitted MHR body to gravity without changing its articulation.

SAM3D estimates the body's global rotation relative to the camera.  From a
single front view the forward/backward tilt is almost unobservable, so fitted
reference poses and whole video clips can lean several degrees.  This rotates
only ``global_rot`` so the median ankle-midpoint -> shoulder-midpoint axis is
vertical and regenerates the MHR outputs.  A clip gets one rotation about its
median ankle position, as a camera pitch would, so real bends and crouches keep
their lean; a single pose keeps its feet where they were.
"""
from __future__ import annotations

from copy import deepcopy
from typing import Any, Mapping

import numpy as np
import torch

from comfy.ldm.sam3d_body.utils import euler_to_rotmat, rotmat_to_euler

# mhr70 keypoints (COCO body order for the first 17).
SHOULDERS = (5, 6)
ANKLES = (13, 14)
# Pose-data vectors are in the camera frame (+X right, +Y down, +Z forward);
# MHR forward output is converted with this flip.
CAMERA_FROM_MHR = np.diag([1.0, -1.0, -1.0])
# These body_pose_params are no rotations: they move joints along the spine, neck, clavicles, arms, hips and legs.
PROPORTIONS = slice(124, 130)


def body_axis(keypoints: np.ndarray) -> np.ndarray:
    keypoints = np.asarray(keypoints, dtype=np.float64)
    axis = keypoints[list(SHOULDERS)].mean(0) - keypoints[list(ANKLES)].mean(0)
    norm = np.linalg.norm(axis)
    if not np.isfinite(norm) or norm < 1e-6:
        raise ValueError("cannot measure the body axis from shoulder/ankle keypoints")
    return axis / norm


def leveling_rotation(axis: np.ndarray) -> np.ndarray:
    """Smallest camera-frame rotation taking ``axis`` to camera up (0, -1, 0)."""
    up = np.array([0.0, -1.0, 0.0])
    cross = np.cross(axis, up)
    sin, cos = np.linalg.norm(cross), float(np.dot(axis, up))
    if sin < 1e-9:
        if cos > 0:
            return np.eye(3)
        raise ValueError("fitted body is upside down relative to the camera")
    k = cross / sin
    skew = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + sin * skew + (1 - cos) * skew @ skew


def tilt_degrees(axis: np.ndarray) -> dict[str, float]:
    """Forward (toward camera, -Z) and sideways (+X) lean of a camera-frame axis."""
    up = -axis[1]
    return {
        "toward_camera_deg": float(np.degrees(np.arctan2(-axis[2], up))),
        "sideways_deg": float(np.degrees(np.arctan2(axis[0], up))),
    }


def _regenerate(head: Any, person: dict, global_rot: np.ndarray, body_pose: np.ndarray, ankle: np.ndarray) -> None:
    """Rebuild the MHR outputs of ``person`` in place, with the ankle midpoint at ``ankle`` in the camera frame."""
    device = head.scale_mean.device

    def tensor(value):
        return torch.as_tensor(np.asarray(value, dtype=np.float32)[None], device=device)

    global_rot = tensor(global_rot)
    verts, kp3d_full, joint_coords, model_params, joint_rotmats = head.mhr_forward(
        global_trans=torch.zeros_like(global_rot), global_rot=global_rot, body_pose_params=tensor(body_pose),
        **{key: tensor(person[key]) for key in ("hand_pose_params", "scale_params", "shape_params", "expr_params")},
        return_keypoints=True, return_joint_coords=True, return_model_params=True, return_joint_rotations=True,
    )
    flip = torch.as_tensor(CAMERA_FROM_MHR.diagonal().copy(), dtype=verts.dtype, device=device)
    verts, kp3d_full, joint_coords = verts[0] * flip, kp3d_full[0] * flip, joint_coords[0] * flip
    kp3d, face3d = kp3d_full[:70].cpu().numpy(), kp3d_full[70:].cpu().numpy()
    focal = float(np.asarray(person["focal_length"]).reshape(-1)[0])
    # Principal point recovered from the original projection of keypoint 0.
    x, y, z = np.asarray(person["pred_keypoints_3d"], dtype=np.float32)[0] + np.asarray(person["pred_cam_t"], dtype=np.float32).reshape(3)
    principal = np.asarray(person["pred_keypoints_2d"], dtype=np.float32)[0] - focal * np.array([x, y]) / max(float(z), 1e-6)
    cam_t = ankle - kp3d[list(ANKLES)].mean(0)

    def project(points):
        camera_points = points + cam_t
        return principal + focal * camera_points[:, :2] / np.maximum(camera_points[:, 2:3], 1e-6)

    person.update(
        global_rot=global_rot[0].cpu().numpy(),
        body_pose_params=np.asarray(body_pose, dtype=np.float32),
        pred_vertices=verts.cpu().numpy(),
        pred_keypoints_3d=kp3d,
        pred_keypoints_2d=project(kp3d),
        pred_face_keypoints_3d=face3d,
        pred_face_keypoints_2d=project(face3d),
        pred_joint_coords=joint_coords.cpu().numpy(),
        pred_global_rots=joint_rotmats[0].cpu().numpy(),
        mhr_model_params=model_params[0].cpu().numpy(),
        pred_cam_t=cam_t.astype(np.float32),
    )


def _ankle(person: Mapping[str, Any]) -> np.ndarray:
    return np.asarray(person["pred_keypoints_3d"], dtype=np.float32)[list(ANKLES)].mean(0) + np.asarray(person["pred_cam_t"], dtype=np.float32).reshape(3)


def use_rest_proportions(inner: Any, motion_pose_data: Mapping[str, Any], rest_pose_data: Mapping[str, Any], person_index: int = 0) -> dict:
    """Give every motion frame the character's bone lengths instead of those of the person in the video."""
    rest = np.asarray(rest_pose_data["frames"][0][person_index]["body_pose_params"], dtype=np.float32)
    result = {**motion_pose_data, "frames": [[dict(person) for person in frame] for frame in motion_pose_data["frames"]]}
    for frame in result["frames"]:
        if person_index < len(frame):
            person = frame[person_index]
            body_pose = np.array(person["body_pose_params"], dtype=np.float32)
            body_pose[PROPORTIONS] = rest[PROPORTIONS]
            _regenerate(inner.head_pose, person, person["global_rot"], body_pose, _ankle(person))
    return result


def level_pose_to_gravity(inner: Any, pose_data: Mapping[str, Any], person_index: int = 0, reference: str = "clip_median"):
    """``reference="first_frame"`` levels a clip known to start upright (e.g. from the character sheet pose) on that frame."""
    head = inner.head_pose
    device = head.scale_mean.device
    result = deepcopy(dict(pose_data))
    result["frames"] = [[dict(person) for person in frame] for frame in pose_data["frames"]]
    people = [(i, frame[person_index]) for i, frame in enumerate(result["frames"]) if person_index < len(frame)]
    if not people:
        raise ValueError(f"no person {person_index} in pose data")
    axes = [body_axis(person["pred_keypoints_3d"]) for _, person in people]
    axis = axes[0].copy() if reference == "first_frame" else np.median(axes, 0)
    axis /= np.linalg.norm(axis)
    r_cam = leveling_rotation(axis)
    r_mhr = CAMERA_FROM_MHR @ r_cam @ CAMERA_FROM_MHR
    pivot = np.median([np.asarray(p["pred_keypoints_3d"])[list(ANKLES)].mean(0) + np.asarray(p["pred_cam_t"]).reshape(3) for _, p in people], 0)
    report = []
    for frame_index, person in people:
        before = body_axis(person["pred_keypoints_3d"])

        global_rot = torch.as_tensor(np.asarray(person["global_rot"], dtype=np.float32)[None], device=device)
        rotated = torch.as_tensor(r_mhr, dtype=global_rot.dtype, device=device) @ euler_to_rotmat("xyz", global_rot)
        # Rotate the camera-frame ankles rigidly about the clip pivot.
        ankle = r_cam @ (_ankle(person) - pivot) + pivot
        _regenerate(head, person, rotmat_to_euler("xyz", rotated)[0].cpu().numpy(), person["body_pose_params"], ankle)
        after = body_axis(person["pred_keypoints_3d"])
        report.append({"frame": frame_index, "before": tilt_degrees(before), "after": tilt_degrees(after)})
    return result, {"method": "ankle_mid_to_shoulder_mid_vertical", "reference": reference, "correction": tilt_degrees(axis), "frames": report}
