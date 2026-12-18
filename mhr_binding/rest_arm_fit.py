"""Fit the arms of the rest pose to the character's own arms before binding.

The rest pose comes from one front view, which does not show how far a forearm points toward the camera, so SAM 3D Body
bends the elbows by a natural 5 to 25 degrees. Bound to straight arms, every elbow would stay that much too straight in motion."""
from copy import deepcopy

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

ARMS = ((39, 40, 42), (75, 76, 78))  # shoulder, elbow, wrist of the MHR skeleton; the elbow bends about +z of the shoulder joint
MIN_MISMATCH_DEG, MIN_OFFSET_M = 4., .01
FLIP = np.array((1., -1., -1.))


def _unit(vector):
    return vector / np.linalg.norm(vector)


def _angle(a, b):
    return float(np.degrees(np.arccos(np.clip(_unit(a) @ _unit(b), -1., 1.))))


def _off_line(point, center, direction):
    offset = point - center
    return offset - (offset @ direction) * direction


def _subtree(parents, root):
    inside = np.zeros(len(parents), dtype=bool)
    for joint in range(len(parents)):
        ancestor = joint
        while ancestor >= 0 and ancestor != root and parents[ancestor] != ancestor:
            ancestor = parents[ancestor]
        inside[joint] = ancestor == root
    return inside


def _slab(centers, areas, inside):
    return (centers[inside] * areas[inside, None]).sum(0) / areas[inside].sum() if areas[inside].sum() > 0 else None


def _forearm_line(centers, areas, elbow, wrist):
    """Centre line of the forearm surface from slice centroids between 20 and 90 % of its length: (point, direction) or None."""
    direction, length = _unit(wrist - elbow), np.linalg.norm(wrist - elbow)
    edges = np.linspace(.2, .9, 15)
    for _ in range(4):  # the slices start out along the rig's forearm and turn to the surface's own
        along = (centers - elbow) @ direction / length
        slices = [_slab(centers, areas, (along >= low) & (along < high)) for low, high in zip(edges[:-1], edges[1:])]
        slices = np.array([s for s in slices if s is not None])
        if len(slices) < 10:
            return None
        center = slices.mean(0)
        axis = np.linalg.svd(slices - center)[2][0]
        direction = axis if axis @ direction > 0 else -axis
    return center, direction


def _solve(shoulder, elbow, wrist, hinge, center, direction, elbow_center):
    """Shoulder swing (two angles; the twist of a straight arm cannot be seen) and elbow bend that lay the forearm bone on the line."""
    upper = _unit(elbow - shoulder)
    hinge = _unit(hinge - (hinge @ upper) * upper)
    side, forearm = np.cross(upper, hinge), wrist - elbow
    length = np.linalg.norm(forearm)
    flexion = np.arctan2(np.cross(upper, forearm) @ hinge, upper @ forearm)

    def pose(x):
        swing = Rotation.from_rotvec(x[0] * hinge + x[1] * side)
        bend = Rotation.from_rotvec(x[2] * swing.apply(hinge))
        new_elbow = shoulder + swing.apply(elbow - shoulder)
        return swing, bend, new_elbow, new_elbow + (bend * swing).apply(forearm)

    def residuals(x):
        swing, _, new_elbow, new_wrist = pose(x)
        return np.concatenate([length * (_unit(new_wrist - new_elbow) - direction), _off_line(new_wrist, center, direction),
                               _off_line(new_elbow, elbow_center, swing.apply(upper)), .01 * x])

    start = (0., 0., max(0., -flexion) + 1e-3)  # inside the bounds, which keep the elbow from bending backwards
    return pose(least_squares(residuals, start, bounds=((-1., -1., -flexion), (1., 1., 2.6 - flexion))).x)


def fit_rest_arms(rest_pose_data, character_vertices, character_faces, mhr_vertices, joint_indices, weights, parents):
    """Return (rest pose data, report). ``character_vertices`` are aligned to ``mhr_vertices``, the posed MHR surface of the rest pose.

    The exported skeleton uses pred_global_rots and pred_joint_coords; pred_vertices follow them. An arm that already agrees,
    or whose forearm cannot be measured, is kept."""
    person = rest_pose_data["frames"][0][0]
    rotations = np.array(person["pred_global_rots"], dtype=np.float64)
    joints = np.asarray(person["pred_joint_coords"], dtype=np.float64) * FLIP
    surface = np.asarray(person["pred_vertices"], dtype=np.float64) * FLIP
    nearest = cKDTree(mhr_vertices).query(character_vertices)[1]
    triangles = np.asarray(character_vertices, dtype=np.float64)[character_faces]
    centers = triangles.mean(1)
    areas = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]), axis=1)
    report, changed = {}, False

    for name, (shoulder, elbow, wrist) in zip(("right", "left"), ARMS):
        arm, fore, hand = (_subtree(parents, j) for j in (shoulder, elbow, wrist))
        arm_weight, fore_weight, hand_weight = ((weights * group[joint_indices]).sum(1) for group in (arm, fore, hand))
        of_arm = (arm_weight[nearest] > .5)[character_faces].all(1)
        of_forearm = ((fore_weight[nearest] > .5) & (hand_weight[nearest] < .5))[character_faces].all(1)
        S, E, W = joints[[shoulder, elbow, wrist]]
        line = _forearm_line(centers[of_forearm], areas[of_forearm], E, W)
        elbow_center = _slab(centers[of_arm], areas[of_arm], np.abs((centers[of_arm] - E) @ _unit(E - S)) < .025)
        if line is None or elbow_center is None:
            report[name] = {"status": "kept", "reason": "the character's forearm could not be measured"}
            continue
        center, direction = line
        before = _angle(W - E, direction), float(np.linalg.norm(_off_line(W, center, direction)))
        entry = {"forearm_mismatch_deg": [before[0]], "wrist_offset_m": [before[1]]}
        report[name] = entry
        if before[0] < MIN_MISMATCH_DEG and before[1] < MIN_OFFSET_M:
            entry.update(status="kept", reason="the rest pose already follows the arm")
            continue
        swing, bend, new_E, new_W = _solve(S, E, W, rotations[shoulder][:, 2], center, direction, elbow_center)
        after = _angle(new_W - new_E, direction), float(np.linalg.norm(_off_line(new_W, center, direction)))
        entry["forearm_mismatch_deg"].append(after[0])
        entry["wrist_offset_m"].append(after[1])
        if after[0] > before[0] + 1. or after[1] > before[1] + .002:
            entry.update(status="kept", reason="the fit did not bring the forearm closer")
            continue
        moved = np.where(fore[:, None], new_E + (bend * swing).apply(joints - E), S + swing.apply(joints - S))
        turned = np.where(fore[:, None, None], (bend * swing).as_matrix() @ rotations, swing.as_matrix() @ rotations)
        joints, rotations = np.where(arm[:, None], moved, joints), np.where(arm[:, None, None], turned, rotations)
        upper_part, fore_part = (arm_weight - fore_weight)[:, None], fore_weight[:, None]
        surface = ((1. - upper_part - fore_part) * surface + upper_part * (S + swing.apply(surface - S))
                   + fore_part * (new_E + (bend * swing).apply(surface - E)))
        entry.update(status="fitted", shoulder_swing_deg=float(np.degrees(swing.magnitude())),
                     elbow_bend_change_deg=float(np.degrees(bend.magnitude()) * np.sign(_angle(new_E - S, new_W - new_E) - _angle(E - S, W - E))))
        changed = True

    if not changed:
        return rest_pose_data, {"arms": report}
    fitted = dict(rest_pose_data)
    fitted["frames"] = deepcopy(rest_pose_data["frames"])
    fitted["frames"][0][0].update(pred_global_rots=rotations.astype(np.float32), pred_joint_coords=(joints * FLIP).astype(np.float32),
                                  pred_vertices=(surface * FLIP).astype(np.float32))
    return fitted, {"arms": report}
