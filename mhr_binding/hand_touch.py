"""Note which hand joints lie on the body in the estimator's own reconstruction of the motion.

The motion is fitted to the video with the estimator's body. A hand on the hip lies on that body, but the character's
surface is somewhere else by centimetres: with the same joint angles the hand hovers in front of a thinner character.
Only the pose data still hold the estimator's surface, so its distance to every hand joint is written into the
animated GLB, where arm clearance lays the hand on the character's own body.
"""
import numpy as np
from scipy.spatial import cKDTree

from .arm_weight_blend import _subtree

TOUCH_KEY = "merita_hand_touch"  # in the extras of the animation
HANDS = {"left": (39, 42), "right": (75, 78)}  # shoulder and wrist of the MHR skeleton; the sides as arm_clearance names them
FAR_MM = 60  # farther than this is of no interest
FLIP = np.array((1., -1., -1.))


def _normals(vertices, faces):
    """Vertex normals that point out of a closed surface."""
    cross = np.cross(vertices[faces[:, 1]] - vertices[faces[:, 0]], vertices[faces[:, 2]] - vertices[faces[:, 0]])
    total = np.zeros_like(vertices)
    for corner in range(3):
        np.add.at(total, faces[:, corner], cross)
    total /= np.maximum(np.linalg.norm(total, axis=1, keepdims=True), 1e-12)
    return total if ((vertices - vertices.mean(0)) * total).sum() > 0 else -total


def hand_touch(pose_data, faces, joint_indices, weights, parents, first_motion_frame=0, person_index=0):
    """{side: {"joints": MHR joints of the hand, "mm": per frame the signed distance of each to the body without its arms}}.

    ``faces``, ``joint_indices`` and ``weights`` belong to the surface in pred_vertices. Frames before ``first_motion_frame``
    are the way from the rest pose, where the surface is only blended: nothing is touched there. None when a frame cannot be measured."""
    arms = sorted(set().union(*(_subtree(parents, shoulder) for shoulder, _ in HANDS.values())))
    body = np.flatnonzero((weights * np.isin(joint_indices, arms)).sum(1) < .05)
    hands = {side: sorted(_subtree(parents, wrist)) for side, (_, wrist) in HANDS.items()}
    found = {side: [] for side in HANDS}
    for index, frame in enumerate(pose_data["frames"]):
        if index < (first_motion_frame or 0):
            for side, joints in hands.items():
                found[side].append([FAR_MM] * len(joints))
            continue
        if len(frame) <= person_index or len(frame[person_index]["pred_vertices"]) != len(weights):
            return None
        vertices = np.asarray(frame[person_index]["pred_vertices"], np.float64) * FLIP
        places = np.asarray(frame[person_index]["pred_joint_coords"], np.float64) * FLIP
        normals, tree = _normals(vertices, faces)[body], cKDTree(vertices[body])
        for side, joints in hands.items():
            near = tree.query(places[joints])[1]
            distance = ((places[joints] - vertices[body][near]) * normals[near]).sum(1)
            found[side].append(np.clip(np.round(distance * 1000), -FAR_MM, FAR_MM).astype(int).tolist())
    return {side: {"joints": hands[side], "mm": found[side]} for side in HANDS}
