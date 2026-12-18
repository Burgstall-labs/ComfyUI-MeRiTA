from __future__ import annotations

from copy import deepcopy
from typing import Any, Mapping

import numpy as np

from .bridge import _global_matrices, _local_matrices, _quat_to_rotmat, _rotmat_to_quat, _slerp


HAND_STABILIZATION_METADATA_KEY = "merita_hand_stabilization"
_WRIST_JOINTS = (42, 78)
_PRESETS = {
    "safe_auto": {
        "rotation_deviation_deg": 28.0,
        "rotation_neighbor_span_deg": 55.0,
        "robust_sigma": 4.0,
        "translation_fraction": 0.20,
        "translation_min_m": 0.003,
        "translation_neighbor_fraction": 0.25,
        "blend": 0.75,
        "max_motion_ratio": 1.02,
    },
    "strong": {
        "rotation_deviation_deg": 18.0,
        "rotation_neighbor_span_deg": 85.0,
        "robust_sigma": 3.0,
        "translation_fraction": 0.12,
        "translation_min_m": 0.002,
        "translation_neighbor_fraction": 0.40,
        "blend": 1.0,
        "max_motion_ratio": 1.05,
    },
}


def _joint_depths(parents: np.ndarray) -> np.ndarray:
    depths = np.full(len(parents), -1, dtype=np.int32)

    def depth(joint: int) -> int:
        if depths[joint] >= 0:
            return int(depths[joint])
        parent = int(parents[joint])
        depths[joint] = 0 if parent < 0 or parent == joint else depth(parent) + 1
        return int(depths[joint])

    for joint in range(len(parents)):
        depth(joint)
    return depths


def _descendants(parents: np.ndarray, root: int) -> np.ndarray:
    selected = {int(root)}
    changed = True
    while changed:
        changed = False
        for joint, parent in enumerate(parents):
            if joint not in selected and int(parent) in selected:
                selected.add(joint)
                changed = True
    return np.asarray(sorted(selected), dtype=np.int64)


def _quat_angle_deg(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    dots = np.sum(left * right, axis=-1)
    return np.degrees(2.0 * np.arccos(np.clip(np.abs(dots), 0.0, 1.0)))


def _eligible_triplets(frame_indices: list[int], first_motion_frame: int) -> list[int]:
    lookup = set(frame_indices)
    return [
        frame_index for frame_index in frame_indices
        if frame_index > first_motion_frame
        and frame_index - 1 in lookup
        and frame_index + 1 in lookup
    ]


def _motion_metrics(
    local_quaternions: dict[int, np.ndarray],
    local_translations: dict[int, np.ndarray],
    frame_indices: list[int],
    hand_joints: np.ndarray,
) -> dict[str, float]:
    angular_steps = []
    translation_steps = []
    bone_lengths = []
    for frame_index in frame_indices:
        bone_lengths.append(np.linalg.norm(local_translations[frame_index][hand_joints], axis=-1))
        if frame_index - 1 not in local_quaternions:
            continue
        angular_steps.extend(_quat_angle_deg(
            local_quaternions[frame_index - 1][hand_joints],
            local_quaternions[frame_index][hand_joints],
        ).tolist())
        translation_steps.extend(np.linalg.norm(
            local_translations[frame_index][hand_joints]
            - local_translations[frame_index - 1][hand_joints],
            axis=-1,
        ).tolist())
    lengths = np.asarray(bone_lengths, dtype=np.float64)
    median_lengths = np.median(lengths, axis=0) if len(lengths) else np.empty(0)
    relative_length_error = np.abs(lengths - median_lengths) / np.maximum(median_lengths, 1e-6) if len(lengths) else np.empty(0)
    return {
        "max_angular_step_deg": float(max(angular_steps, default=0.0)),
        "max_translation_step_m": float(max(translation_steps, default=0.0)),
        "max_bone_length_deviation": float(np.max(relative_length_error)) if relative_length_error.size else 0.0,
    }


def stabilize_hand_motion(
    pose_data: Mapping[str, Any],
    parents: np.ndarray,
    person_index: int = 0,
    preset: str = "safe_auto",
) -> tuple[Mapping[str, Any], dict[str, Any]]:
    requested = str(preset)
    if requested not in ("off", "safe_auto", "strong"):
        raise ValueError(f"Unsupported hand motion cleanup preset: {requested}")
    report: dict[str, Any] = {
        "requested_preset": requested,
        "resolved_preset": requested,
        "status": "off" if requested == "off" else "skipped",
        "acceptance_decision": "baseline",
        "affected_frame_count": 0,
        "affected_joint_count": 0,
        "rotation_spike_count": 0,
        "translation_spike_count": 0,
    }
    if requested == "off":
        return pose_data, report

    parents = np.asarray(parents, dtype=np.int64)
    if parents.ndim != 1 or len(parents) <= max(_WRIST_JOINTS):
        report["skip_reason"] = "MHR wrist joints 42 and 78 are unavailable"
        return pose_data, report

    frames = pose_data.get("frames", [])
    local_matrices: dict[int, np.ndarray] = {}
    global_matrices: dict[int, np.ndarray] = {}
    skipped_frames = 0
    for frame_index, frame in enumerate(frames):
        if person_index >= len(frame):
            skipped_frames += 1
            continue
        person = frame[person_index]
        rotations = np.asarray(person.get("pred_global_rots", []))
        joints = np.asarray(person.get("pred_joint_coords", []))
        if rotations.shape != (len(parents), 3, 3) or joints.shape != (len(parents), 3):
            skipped_frames += 1
            continue
        globals_ = _global_matrices(person)
        global_matrices[frame_index] = globals_
        local_matrices[frame_index] = _local_matrices(globals_, parents)

    frame_indices = sorted(local_matrices)
    first_motion_frame = int(pose_data.get("merita_bridge", {}).get("first_motion_frame", -1))
    eligible = _eligible_triplets(frame_indices, first_motion_frame)
    report["input_frame_count"] = len(frames)
    report["usable_frame_count"] = len(frame_indices)
    report["skipped_frame_count"] = skipped_frames
    report["preserved_through_frame"] = first_motion_frame
    if not eligible:
        report["skip_reason"] = "fewer than three consecutive motion frames are available"
        return pose_data, report

    left = _descendants(parents, _WRIST_JOINTS[1])
    right = _descendants(parents, _WRIST_JOINTS[0])
    hand_joints = np.unique(np.concatenate((left, right)))
    depths = _joint_depths(parents)
    hand_order = hand_joints[np.argsort(depths[hand_joints], kind="stable")]
    report["hand_joint_count"] = int(len(hand_joints))
    report["left_hand_joint_count"] = int(len(left))
    report["right_hand_joint_count"] = int(len(right))

    quaternions = {index: _rotmat_to_quat(local_matrices[index][..., :3, :3]) for index in frame_indices}
    translations = {index: local_matrices[index][..., :3, 3].copy() for index in frame_indices}
    settings = _PRESETS[requested]
    rotation_deviation: dict[tuple[int, int], float] = {}
    rotation_span: dict[tuple[int, int], float] = {}
    translation_deviation: dict[tuple[int, int], float] = {}
    translation_span: dict[tuple[int, int], float] = {}
    for frame_index in eligible:
        for joint in hand_joints:
            midpoint = _slerp(quaternions[frame_index - 1][joint], quaternions[frame_index + 1][joint], 0.5)
            rotation_deviation[(frame_index, int(joint))] = float(_quat_angle_deg(quaternions[frame_index][joint], midpoint))
            rotation_span[(frame_index, int(joint))] = float(_quat_angle_deg(
                quaternions[frame_index - 1][joint], quaternions[frame_index + 1][joint]
            ))
            translation_midpoint = 0.5 * (translations[frame_index - 1][joint] + translations[frame_index + 1][joint])
            translation_deviation[(frame_index, int(joint))] = float(np.linalg.norm(
                translations[frame_index][joint] - translation_midpoint
            ))
            translation_span[(frame_index, int(joint))] = float(np.linalg.norm(
                translations[frame_index - 1][joint] - translations[frame_index + 1][joint]
            ))

    bone_lengths = {
        int(joint): float(np.median([
            np.linalg.norm(translations[index][joint]) for index in frame_indices
        ]))
        for joint in hand_joints
    }
    rotation_flags: set[tuple[int, int]] = set()
    translation_flags: set[tuple[int, int]] = set()
    for joint in hand_joints:
        joint = int(joint)
        deviations = np.asarray([
            rotation_deviation[(index, joint)] for index in eligible
            if rotation_span[(index, joint)] <= settings["rotation_neighbor_span_deg"]
        ])
        median = float(np.median(deviations)) if deviations.size else 0.0
        sigma = 1.4826 * float(np.median(np.abs(deviations - median))) if deviations.size else 0.0
        minimum = settings["rotation_deviation_deg"] * (1.4 if joint in _WRIST_JOINTS else 1.0)
        threshold = max(minimum, median + settings["robust_sigma"] * max(sigma, 1.0))
        for frame_index in eligible:
            key = (frame_index, joint)
            if rotation_deviation[key] > threshold and rotation_span[key] <= settings["rotation_neighbor_span_deg"]:
                rotation_flags.add(key)
            translation_threshold = max(settings["translation_min_m"], settings["translation_fraction"] * bone_lengths[joint])
            translation_neighbor_limit = max(settings["translation_min_m"], settings["translation_neighbor_fraction"] * bone_lengths[joint])
            if translation_deviation[key] > translation_threshold and translation_span[key] <= translation_neighbor_limit:
                translation_flags.add(key)

    rotation_flags = {
        key for key in rotation_flags
        if (key[0] - 1, key[1]) not in rotation_flags and (key[0] + 1, key[1]) not in rotation_flags
    }
    translation_flags = {
        key for key in translation_flags
        if (key[0] - 1, key[1]) not in translation_flags and (key[0] + 1, key[1]) not in translation_flags
    }
    report["rotation_spike_count"] = len(rotation_flags)
    report["translation_spike_count"] = len(translation_flags)
    all_flags = rotation_flags | translation_flags
    if not all_flags:
        output = deepcopy(dict(pose_data))
        report["status"] = "no_spikes"
        report["acceptance_decision"] = "baseline"
        output[HAND_STABILIZATION_METADATA_KEY] = report
        return output, report

    candidate_local = {index: matrix.copy() for index, matrix in local_matrices.items()}
    candidate_quaternions = {index: value.copy() for index, value in quaternions.items()}
    candidate_translations = {index: value.copy() for index, value in translations.items()}
    blend = settings["blend"]
    for frame_index, joint in rotation_flags:
        midpoint = _slerp(quaternions[frame_index - 1][joint], quaternions[frame_index + 1][joint], 0.5)
        candidate_quaternions[frame_index][joint] = _slerp(quaternions[frame_index][joint], midpoint, blend)
        candidate_local[frame_index][joint, :3, :3] = _quat_to_rotmat(candidate_quaternions[frame_index][joint])
    for frame_index, joint in translation_flags:
        midpoint = 0.5 * (translations[frame_index - 1][joint] + translations[frame_index + 1][joint])
        candidate_translations[frame_index][joint] = (1.0 - blend) * translations[frame_index][joint] + blend * midpoint
        candidate_local[frame_index][joint, :3, 3] = candidate_translations[frame_index][joint]

    baseline_metrics = _motion_metrics(quaternions, translations, frame_indices, hand_joints)
    candidate_metrics = _motion_metrics(candidate_quaternions, candidate_translations, frame_indices, hand_joints)
    rotation_before = sum(rotation_deviation[key] for key in rotation_flags)
    rotation_after = 0.0
    for frame_index, joint in rotation_flags:
        midpoint = _slerp(candidate_quaternions[frame_index - 1][joint], candidate_quaternions[frame_index + 1][joint], 0.5)
        rotation_after += float(_quat_angle_deg(candidate_quaternions[frame_index][joint], midpoint))
    translation_before = sum(translation_deviation[key] for key in translation_flags)
    translation_after = 0.0
    for frame_index, joint in translation_flags:
        midpoint = 0.5 * (candidate_translations[frame_index - 1][joint] + candidate_translations[frame_index + 1][joint])
        translation_after += float(np.linalg.norm(candidate_translations[frame_index][joint] - midpoint))

    report["baseline_metrics"] = baseline_metrics
    report["candidate_metrics"] = candidate_metrics
    report["detected_rotation_deviation_sum_deg"] = {"baseline": rotation_before, "candidate": rotation_after}
    report["detected_translation_deviation_sum_m"] = {"baseline": translation_before, "candidate": translation_after}
    motion_limit = settings["max_motion_ratio"]
    accepted = (
        (not rotation_flags or rotation_after < rotation_before - 1e-6)
        and (not translation_flags or translation_after < translation_before - 1e-9)
        and candidate_metrics["max_angular_step_deg"] <= baseline_metrics["max_angular_step_deg"] * motion_limit + 1e-4
        and candidate_metrics["max_translation_step_m"] <= baseline_metrics["max_translation_step_m"] * motion_limit + 1e-7
        and candidate_metrics["max_bone_length_deviation"] <= baseline_metrics["max_bone_length_deviation"] + 1e-6
    )
    if not accepted:
        output = deepcopy(dict(pose_data))
        report["status"] = "rolled_back"
        report["acceptance_decision"] = "baseline"
        output[HAND_STABILIZATION_METADATA_KEY] = report
        return output, report

    output = deepcopy(dict(pose_data))
    affected_frames = sorted({frame_index for frame_index, _ in all_flags})
    corrected_joints = sorted({joint for _, joint in all_flags})
    affected_by_frame = {
        frame_index: np.unique(np.concatenate([
            _descendants(parents, joint)
            for flagged_frame, joint in all_flags
            if flagged_frame == frame_index
        ]))
        for frame_index in affected_frames
    }
    affected_joints = sorted({int(joint) for joints in affected_by_frame.values() for joint in joints})
    for frame_index in affected_frames:
        candidate_global = global_matrices[frame_index].copy()
        affected = set(affected_by_frame[frame_index].tolist())
        for joint in hand_order:
            if int(joint) not in affected:
                continue
            parent = int(parents[joint])
            candidate_global[joint] = candidate_global[parent] @ candidate_local[frame_index][joint]
        person = output["frames"][frame_index][person_index]
        rotations_dtype = np.asarray(person["pred_global_rots"]).dtype
        joints_dtype = np.asarray(person["pred_joint_coords"]).dtype
        person["pred_global_rots"] = candidate_global[..., :3, :3].astype(rotations_dtype)
        joints = candidate_global[..., :3, 3].copy()
        joints[..., 1:] *= -1.0
        person["pred_joint_coords"] = joints.astype(joints_dtype)

    report["status"] = "accepted"
    report["acceptance_decision"] = "candidate"
    report["affected_frame_count"] = len(affected_frames)
    report["affected_joint_count"] = len(affected_joints)
    report["corrected_joint_count"] = len(corrected_joints)
    report["affected_frames"] = affected_frames
    report["affected_joints"] = affected_joints
    report["corrected_joints"] = corrected_joints
    output[HAND_STABILIZATION_METADATA_KEY] = report
    return output, report
