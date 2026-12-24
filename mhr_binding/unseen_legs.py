"""Legs the camera did not see.

SAM 3D Body gives every frame a whole body. When the picture ends above the knees the legs are a guess that changes from
frame to frame: feet kick, toes point up and no floor fits. Such a leg stands as in the character's own rest pose, below the
hip of the clip and turned the way the pelvis faces."""
from __future__ import annotations

from typing import Any, Mapping

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .bridge import _global_matrices, _quat_to_rotmat, _rotmat_to_quat, _slerp
from .grounding import LEGS_UNSEEN_KEY

PELVIS = 1
HIPS = {"left": 2, "right": 18}  # MHR joints
KNEE_ANKLE = {"left": (11, 13), "right": (12, 14)}  # mhr70 keypoints
FADE = 3.0  # frames of a 24 fps video, between a seen and an unseen leg
TURN = 12.0  # the same, for the direction of the feet
FLIP = np.array([1.0, -1.0, -1.0])


def unseen_legs(people: list[Mapping[str, Any]], image_size: Any) -> np.ndarray:
    """(2, frames): the knee and the ankle of the left and right leg are both outside the picture."""
    out = np.zeros((2, len(people)), dtype=bool)
    if image_size is None:
        return out
    height, width = (float(v) for v in image_size[:2])
    for t, person in enumerate(people):
        marks = person.get("pred_keypoints_2d")
        if marks is None or len(marks) <= max(KNEE_ANKLE["right"]):
            continue
        x, y = np.asarray(marks, dtype=np.float64)[:, :2].T
        outside = ~((x >= 0) & (x < width) & (y >= 0) & (y < height))
        for side, joints in enumerate(KNEE_ANKLE.values()):
            out[side, t] = outside[list(joints)].all()
    return out


def _below(parents: np.ndarray, top: int) -> list[int]:
    found = [top]
    for joint in found:
        found += [int(j) for j in np.flatnonzero(parents == joint) if j != joint]
    return found


def _headings(rotations: np.ndarray, fps: float = 24.0) -> np.ndarray:
    """(frames, 3, 3): how far each rotation turns about the vertical, without quick twists: standing feet follow the hips slowly."""
    _, y, _, w = _rotmat_to_quat(rotations).T
    angle = gaussian_filter1d(np.unwrap(2 * np.arctan2(y, w)), TURN * fps / 24, mode="nearest")
    out = np.repeat(np.eye(3)[None], len(angle), axis=0)
    out[:, 0, 0] = out[:, 2, 2] = np.cos(angle)
    out[:, 0, 2] = np.sin(angle)
    out[:, 2, 0] = -out[:, 0, 2]
    return out


def _stand(person: dict, rest: np.ndarray, turn: np.ndarray, parents: np.ndarray, joints: list[int], skin: tuple, weight: float) -> None:
    old = _global_matrices(person)
    new = old.copy()
    start = _rotmat_to_quat(old[joints, :3, :3])
    new[joints, :3, :3] = _quat_to_rotmat(_slerp(start, _rotmat_to_quat(turn @ rest[joints, :3, :3]), weight))
    for joint in joints[1:]:
        parent = parents[joint]
        new[joint, :3, 3] = new[parent, :3, 3] + new[parent, :3, :3] @ old[parent, :3, :3].T @ (old[joint, :3, 3] - old[parent, :3, 3])
    rotations, places = (np.array(person[key]) for key in ("pred_global_rots", "pred_joint_coords"))
    rotations[joints], places[joints] = new[joints, :3, :3], new[joints, :3, 3] * FLIP
    points, of, share = skin
    vertices = np.array(person["pred_vertices"])
    move = new @ np.linalg.inv(old)
    v = np.c_[vertices[points] * FLIP, np.ones(len(points))]
    vertices[points] = np.einsum("vk,vkab,vb->va", share, move[of], v)[:, :3] * FLIP
    person.update(pred_global_rots=rotations, pred_joint_coords=places, pred_vertices=vertices)


def stand_on_unseen_legs(motion_pose_data: Mapping[str, Any], rest_pose_data: Mapping[str, Any], rig: Any, person_index: int = 0, fps: float = 24.0) -> tuple[dict, dict]:
    """rig: parents, lbs_joints and lbs_weights of the MHR body. The motion already has the bone lengths of the rest pose."""
    result = {**motion_pose_data, "frames": [[dict(person) for person in frame] for frame in motion_pose_data["frames"]]}
    people = [frame[person_index] for frame in result["frames"]]
    unseen = unseen_legs(people, motion_pose_data.get("image_size"))
    report = {"frames": {side: int(row.sum()) for side, row in zip(HIPS, unseen)}, "of": len(people)}
    if not unseen.any():
        return result, report
    for person, both in zip(people, unseen.all(0)):
        person[LEGS_UNSEEN_KEY] = bool(both)
    rest = _global_matrices(rest_pose_data["frames"][0][person_index])
    parents = np.asarray(rig.parents, dtype=np.int64)
    turns = _headings(np.stack([np.asarray(person["pred_global_rots"][PELVIS], dtype=np.float64) for person in people]) @ rest[PELVIS, :3, :3].T, fps)
    of, share = np.asarray(rig.lbs_joints, dtype=np.int64), np.asarray(rig.lbs_weights, dtype=np.float64)
    for row, hip in zip(unseen, HIPS.values()):
        if not row.any():
            continue
        joints = _below(parents, hip)
        points = np.flatnonzero((np.isin(of, joints) & (share > 0)).any(1))
        skin = (points, of[points], share[points] / share[points].sum(1, keepdims=True))
        for person, turn, weight in zip(people, turns, gaussian_filter1d(row.astype(np.float64), FADE * fps / 24, mode="nearest")):
            if weight > 1e-3:
                _stand(person, rest, turn, parents, joints, skin, min(weight, 1.0))
    return result, report
