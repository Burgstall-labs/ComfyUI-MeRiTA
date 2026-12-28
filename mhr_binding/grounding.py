from copy import deepcopy

import numpy as np
from scipy.ndimage import gaussian_filter1d, uniform_filter1d


BRIDGE_METADATA_KEY = "merita_bridge"
GROUNDING_METADATA_KEY = "merita_ground_motion"
ROOT_TRANSLATION_KEY = "merita_root_translation_mhr"
LEGS_UNSEEN_KEY = "merita_legs_unseen"  # both legs of this frame are outside the picture
# pred_joint_coords is the MHR skeleton (contact_ik.LEGS): l_foot and r_foot. 13 and 14 are ankles only in the mhr70 keypoints.
ANKLE_JOINTS = (4, 20)


def resolve_grounding_settings(ground_motion_preset, camera_translation_cue="preset", contact_lock="preset"):
    presets = {
        "off": {"camera_translation_cue": "off", "contact_lock": "off"},
        "safe_auto": {"camera_translation_cue": "centered", "contact_lock": "conservative"},
        "strong": {"camera_translation_cue": "centered", "contact_lock": "strong"},
    }
    if ground_motion_preset not in presets:
        raise ValueError(f"Unsupported ground_motion_preset: {ground_motion_preset}")
    if camera_translation_cue not in ("preset", "off", "centered"):
        raise ValueError(f"Unsupported camera_translation_cue: {camera_translation_cue}")
    if contact_lock not in ("preset", "off", "conservative", "strong"):
        raise ValueError(f"Unsupported contact_lock: {contact_lock}")
    resolved = dict(presets[ground_motion_preset])
    if camera_translation_cue != "preset":
        resolved["camera_translation_cue"] = camera_translation_cue
    if contact_lock != "preset":
        resolved["contact_lock"] = contact_lock
    return {
        "requested": {
            "ground_motion_preset": ground_motion_preset,
            "camera_translation_cue": camera_translation_cue,
            "contact_lock": contact_lock,
        },
        "resolved": resolved,
    }


def _unflip(values):
    result = np.asarray(values, dtype=np.float64).copy()
    result[..., 1:] *= -1.0
    return result


def _flip(values):
    result = np.asarray(values, dtype=np.float32).copy()
    result[..., 1:] *= -1.0
    return result


def _selected_people(pose_data, person_index):
    people = []
    for frame_index, frame in enumerate(pose_data.get("frames", [])):
        if person_index >= len(frame):
            raise ValueError(f"Ground MHR Motion frame {frame_index} has no person at index {person_index}")
        person = frame[person_index]
        for key in ("pred_joint_coords", "pred_vertices"):
            if person.get(key) is None:
                raise ValueError(f"Ground MHR Motion frame {frame_index} is missing {key}")
        people.append(person)
    if not people:
        raise ValueError("Ground MHR Motion received no pose frames")
    return people


def _foot_masks(vertices, ankles, body_height):
    horizontal = vertices[:, None, (0, 2)] - ankles[None, :, (0, 2)]
    vertical = vertices[:, None, 1] - ankles[None, :, 1]
    distances = np.linalg.norm(horizontal, axis=-1) + np.maximum(vertical, 0.0) * 0.5
    nearest = np.argmin(distances, axis=1)
    masks = []
    for side in range(2):
        mask = (
            (nearest == side)
            & (np.linalg.norm(horizontal[:, side], axis=1) <= body_height * 0.2)
            & (vertical[:, side] <= body_height * 0.08)
            & (vertical[:, side] >= -body_height * 0.16)
        )
        indices = np.flatnonzero(mask)
        if len(indices) < 20:
            indices = np.argsort(distances[:, side])[:min(256, len(vertices))]
        masks.append(indices)
    return masks


def _sole_tracks(people, motion_start):
    first = people[motion_start]
    first_vertices = _unflip(first["pred_vertices"])
    first_joints = _unflip(first["pred_joint_coords"])
    if len(first_joints) <= max(ANKLE_JOINTS):
        raise ValueError("Ground MHR Motion requires MHR ankle joints 4 and 20")
    body_height = float(np.ptp(_unflip(people[0]["pred_vertices"])[:, 1]))  # the rest pose, where there is one: a clip may begin crouched
    if not np.isfinite(body_height) or body_height <= 1e-6:
        raise ValueError("Ground MHR Motion could not determine body height")
    masks = _foot_masks(first_vertices, first_joints[list(ANKLE_JOINTS)], body_height)
    tracks = np.empty((2, len(people), 3), dtype=np.float64)
    for frame_index, person in enumerate(people):
        vertices = _unflip(person["pred_vertices"])
        if len(vertices) != len(first_vertices):
            raise ValueError("Ground MHR Motion requires fixed MHR vertex topology")
        for side, indices in enumerate(masks):
            points = vertices[indices]
            cutoff = np.percentile(points[:, 1], 12)
            low = points[points[:, 1] <= cutoff]
            tracks[side, frame_index, 0] = float(np.median(low[:, 0]))
            tracks[side, frame_index, 1] = float(np.percentile(points[:, 1], 2))
            tracks[side, frame_index, 2] = float(np.median(low[:, 2]))
    return tracks, body_height, [int(len(mask)) for mask in masks]


def _runs(mask):
    start = None
    result = []
    for index, value in enumerate(np.append(mask, False)):
        if value and start is None:
            start = index
        elif not value and start is not None:
            result.append((start, index))
            start = None
    return result


def _at(frames, fps):
    """so many frames of a 24 fps video, at another frame rate"""
    return max(1, int(round(frames * fps / 24.0)))


def _clean_contacts(mask, fps=24.0):
    minimum_length, maximum_gap = _at(3, fps), _at(2, fps)
    mask = np.asarray(mask, dtype=bool).copy()
    for start, end in _runs(~mask):
        if start > 0 and end < len(mask) and end - start <= maximum_gap:
            mask[start:end] = True
    for start, end in _runs(mask):
        if end - start < minimum_length:
            mask[start:end] = False
    return mask


def _grounded_frames(sole_tracks, body_height, motion_start, strength, camera, camera_available, unseen=False, fps=24.0):
    """Motion frames in which the lower sole stands on the floor.

    Soles are relative to the pelvis, so a crouch and a jump with tucked legs look the same in them. Only the
    camera cue tells them apart: in a jump the pelvis and the lower sole both rise in the camera frame. unseen: frames
    without legs in the picture, where only the camera moves; they stand."""
    if strength == "off":
        return np.zeros(sole_tracks.shape[1], dtype=bool)
    grounded = np.ones(sole_tracks.shape[1], dtype=bool)
    if camera_available:
        lift = sole_tracks[:, :, 1].min(axis=0) + camera[:, 1]
        height_ratio = 0.04 if strength == "conservative" else 0.06
        airborne = (camera[:, 1] > 0.0) & (lift > np.percentile(lift[motion_start:], 5) + body_height * height_ratio)
        grounded = ~_clean_contacts(airborne & ~np.asarray(unseen, dtype=bool), fps)
    grounded[:motion_start] = False
    return grounded


def _contact_masks(sole_tracks, body_height, motion_start, strength, fps, grounded):
    if strength == "off":
        return np.zeros(sole_tracks.shape[:2], dtype=bool)
    height_ratio = 0.04 if strength == "conservative" else 0.06
    vertical_speed_ratio = 0.16 if strength == "conservative" else 0.24
    support = sole_tracks[:, :, 1].min(axis=0)
    contacts = np.zeros(sole_tracks.shape[:2], dtype=bool)
    for side in range(2):
        heights = sole_tracks[side, :, 1] - support
        vertical_speed = np.zeros(len(heights), dtype=np.float64)
        vertical_speed[1:] = np.abs(np.diff(heights)) * fps
        candidate = (
            grounded
            & (heights <= body_height * height_ratio)
            & (vertical_speed <= body_height * vertical_speed_ratio)
        )
        candidate[:motion_start] = False
        contacts[side] = _clean_contacts(candidate, fps)
    return contacts


def _held_feet(sole_tracks, contacts, camera, camera_available, body_height, fps):
    """Which foot holds its place between frame - 1 and frame.

    Feet that move apart or together faster than 0.2 body heights per second cannot both stand still, even with both soles
    on the floor. The camera cue tells which one steps; without it both stay locked and share the step."""
    held = np.zeros_like(contacts)
    held[:, 1:] = contacts[:, 1:] & contacts[:, :-1]
    if not camera_available:
        return held

    def speed(track):
        result = np.zeros(len(track))
        result[1:] = np.linalg.norm(np.diff(uniform_filter1d(track[:, [0, 2]], _at(5, fps), axis=0), axis=0), axis=1) * fps / body_height
        return result

    relative = speed(sole_tracks[0] - sole_tracks[1])
    stepping = relative > 0.06
    for start, end in _runs(stepping):
        stepping[start:end] = relative[start:end].max() > 0.2
    faster = speed(sole_tracks[0] + camera) > speed(sole_tracks[1] + camera)
    held[0] &= ~(stepping & faster)
    held[1] &= ~(stepping & ~faster)
    return held


def _camera_track(people, motion_start, cue, sigma):
    values = []
    for person in people:
        camera = person.get("pred_cam_t")
        if camera is None:
            return np.zeros((len(people), 3), dtype=np.float64), False
        values.append(_unflip(camera))
    camera = np.stack(values)
    camera -= camera[motion_start]
    camera[:motion_start + 1] = 0.0
    if cue == "off":
        return np.zeros_like(camera), False
    camera = gaussian_filter1d(camera, sigma=sigma, axis=0, mode="nearest")
    camera -= camera[motion_start]
    camera[:motion_start + 1] = 0.0
    return camera, True


def _least_squares_root(sole_tracks, contacts, held, grounded, camera, camera_available, ground_height, prefix, settings, fps=24.0):
    frame_count = sole_tracks.shape[1]
    motion_start = len(prefix) - 1
    contact_weight = 16.0 if settings["contact_lock"] == "conservative" else 28.0
    acceleration_weight = (1.5 if settings["contact_lock"] == "conservative" else 1.0) * (fps / 24.0) ** 2
    camera_weight = 0.08 if settings["contact_lock"] == "conservative" else 0.16
    if not camera_available:
        camera_weight = 0.0

    def solve_axis(axis):
        rows = []
        values = []
        weights = []
        for frame in range(motion_start + 1):
            row = np.zeros(frame_count)
            row[frame] = 1.0
            rows.append(row)
            values.append(prefix[frame, axis])
            weights.append(100.0)
        for frame in range(motion_start + 1, frame_count - 1):
            row = np.zeros(frame_count)
            row[frame - 1:frame + 2] = (1.0, -2.0, 1.0)
            rows.append(row)
            values.append(0.0)
            weights.append(acceleration_weight)
        if camera_weight:
            for frame in range(motion_start + 1, frame_count):
                row = np.zeros(frame_count)
                row[frame] = 1.0
                rows.append(row)
                values.append(prefix[-1, axis] + camera[frame, axis])
                weights.append(camera_weight)
        if axis == 1:
            for side in range(2):
                for frame in np.flatnonzero(contacts[side]):
                    row = np.zeros(frame_count)
                    row[frame] = 1.0
                    rows.append(row)
                    values.append(ground_height - sole_tracks[side, frame, 1])
                    weights.append(contact_weight)
            # steps too quick for a contact: the lower sole of a grounded frame stands on the floor all the same
            for frame in np.flatnonzero(grounded & ~contacts.any(axis=0)):
                row = np.zeros(frame_count)
                row[frame] = 1.0
                rows.append(row)
                values.append(ground_height - sole_tracks[:, frame, 1].min())
                weights.append(contact_weight)
        else:
            for side in range(2):
                for frame in np.flatnonzero(held[side]):
                    row = np.zeros(frame_count)
                    row[frame - 1] = -1.0
                    row[frame] = 1.0
                    rows.append(row)
                    values.append(-(sole_tracks[side, frame, axis] - sole_tracks[side, frame - 1, axis]))
                    weights.append(contact_weight * fps / 24.0)
        matrix = np.stack(rows)
        target = np.asarray(values)
        weight = np.asarray(weights)
        return np.linalg.lstsq(matrix * weight[:, None], target * weight, rcond=None)[0]

    root = np.stack([solve_axis(axis) for axis in range(3)], axis=1)
    root[:motion_start + 1] = prefix
    minimum_height = np.min(sole_tracks[:, :, 1] + root[None, :, 1], axis=0)
    correction = np.maximum(ground_height - minimum_height, 0.0)
    correction[:motion_start + 1] = 0.0
    if np.any(correction):
        correction = gaussian_filter1d(correction, sigma=0.75 * fps / 24.0, mode="nearest")
        correction = np.maximum(correction, np.maximum(ground_height - minimum_height, 0.0))
        root[:, 1] += correction
    root[:motion_start + 1] = prefix
    return root


def _softened_height(height, support, grounded, ground_height, body_height):
    """The calmest height of the root that keeps the lower sole of every grounded frame on the floor.

    In a fast spin the measured soles jump by centimetres from frame to frame and the root would jump with them. The sole
    may rise by almost the limit of "feet_on_floor"; within that room the squared acceleration is made as small as
    possible (accelerated projected gradient). Frames in the air keep their height."""
    lowest = np.where(grounded, ground_height - support, height)
    highest = np.where(grounded, lowest + body_height * 0.0095, height)
    result = ahead = np.clip(height, lowest, highest)
    pull, momentum = 0.03, 1.0  # the pull brings the sole back to the floor within about a quarter of a second
    for _ in range(4000):
        acceleration = np.diff(ahead, 2)
        gradient = np.convolve(acceleration, (1.0, -2.0, 1.0)) + pull * (ahead - height)
        moved = np.clip(ahead - gradient / (16.0 + pull), lowest, highest)  # 16: the largest curvature of a squared second difference
        following = (1.0 + np.sqrt(1.0 + 4.0 * momentum ** 2)) / 2.0
        ahead = moved + (momentum - 1.0) / following * (moved - result)
        result, momentum = moved, following
    return result


def _motion_metrics(root, sole_tracks, contacts, held, grounded, ground_height, body_height, fps):
    world = sole_tracks + root[None]
    penetration = np.maximum(ground_height - np.min(world[:, :, 1], axis=0), 0.0)
    floating = (np.min(world[:, :, 1], axis=0) - ground_height)[grounded]
    sliding = []
    for side in range(2):
        delta = np.linalg.norm(np.diff(world[side][:, (0, 2)], axis=0), axis=1) * fps
        sliding.extend(delta[held[side, 1:]])
    sliding = np.asarray(sliding, dtype=np.float64)
    velocity = np.linalg.norm(np.diff(root, axis=0), axis=1) * fps
    lag = _at(1, fps)  # over the same time at every frame rate: a step from one frame to the next would count more the closer the frames are
    acceleration = np.linalg.norm(root[2 * lag:] - 2 * root[lag:-lag] + root[:-2 * lag], axis=1) * (fps / lag) ** 2
    displacement = np.linalg.norm(root - root[0], axis=1)
    return {
        "ground_height_m": float(ground_height),
        "contact_frame_count": int(contacts.sum()),
        "penetrating_frame_count": int(np.sum(penetration > 0.001)),
        "max_penetration_m": float(penetration.max(initial=0.0)),
        "max_floating_m": float(floating.max(initial=0.0)),
        "planted_foot_speed_p50_m_s": float(np.percentile(sliding, 50)) if len(sliding) else 0.0,
        "planted_foot_speed_p95_m_s": float(np.percentile(sliding, 95)) if len(sliding) else 0.0,
        "root_speed_p95_m_s": float(np.percentile(velocity, 95)) if len(velocity) else 0.0,
        "root_acceleration_p99_m_s2": float(np.percentile(acceleration, 99)) if len(acceleration) else 0.0,
        "max_root_displacement_m": float(displacement.max(initial=0.0)),
        "max_root_displacement_over_height": float(displacement.max(initial=0.0) / body_height),
    }


def _seen_travel(root, held, camera, camera_available):
    """A long way is believed when the standing feet and the camera, which know nothing of each other, tell the same"""
    if not camera_available:
        return False
    apart = np.linalg.norm((root - camera)[:, (0, 2)], axis=1).max()
    step = np.linalg.norm(np.diff(root[:, (0, 2)], axis=0), axis=1)
    witnessed = step[held.any(0)[1:]].sum()  # without a standing foot the solver only follows the camera
    return bool(witnessed >= 0.5 * step.sum() and apart <= 0.35 * np.linalg.norm(root[:, (0, 2)], axis=1).max())


def _accept_candidate(preset, baseline, candidate, root, body_height, motion_start, seen_travel=False):
    gates = {
        "finite": bool(np.isfinite(root).all()),
        "prefix_locked": bool(np.max(np.abs(root[:motion_start + 1, [0, 2]]), initial=0.0) <= 1e-7),
        "no_floor_penetration": candidate["max_penetration_m"] <= 0.001,
        "feet_on_floor": candidate["max_floating_m"] <= body_height * 0.01,
        "bounded_displacement": candidate["max_root_displacement_over_height"] <= (2.0 if preset == "safe_auto" else 3.0) or seen_travel,
        "bounded_acceleration": candidate["root_acceleration_p99_m_s2"] <= body_height * 14.0,
    }
    if baseline["contact_frame_count"]:
        baseline_slide = baseline["planted_foot_speed_p95_m_s"]
        gates["contact_not_worse"] = candidate["planted_foot_speed_p95_m_s"] <= baseline_slide + 0.003
        improvements = {
            "penetration": candidate["max_penetration_m"] < baseline["max_penetration_m"] - 0.001,
            "floating": candidate["max_floating_m"] < baseline["max_floating_m"] - 0.001,
            "planted_foot_sliding": candidate["planted_foot_speed_p95_m_s"] < baseline_slide * 0.8 - 1e-6,
        }
    else:
        gates["contact_not_worse"] = True
        improvements = {"penetration": False, "floating": False, "planted_foot_sliding": False}
    if preset == "strong":
        accepted = all(gates.values())
        reason = "strong candidate passed hard ground-motion gates" if accepted else "strong candidate failed hard ground-motion gates"
    else:
        accepted = all(gates.values()) and any(improvements.values())
        reason = "candidate improved grounded motion" if accepted else "candidate failed safe_auto improvement or validity gates"
    return {"accepted": bool(accepted), "reason": reason, "gates": gates, "improvements": improvements}


def solve_ground_motion(
    pose_data,
    fps,
    person_index=0,
    ground_motion_preset="safe_auto",
    camera_translation_cue="preset",
    contact_lock="preset",
):
    settings = resolve_grounding_settings(ground_motion_preset, camera_translation_cue, contact_lock)
    report = dict(settings)
    if settings["resolved"] == {"camera_translation_cue": "off", "contact_lock": "off"}:
        report["decision"] = {"accepted": False, "reason": "ground motion is off", "gates": {}, "improvements": {}}
        report["status"] = "off"
        return pose_data, report

    people = _selected_people(pose_data, int(person_index))
    bridge = pose_data.get(BRIDGE_METADATA_KEY, {})
    motion_start = int(bridge.get("first_motion_frame", 0))
    motion_start = max(0, min(motion_start, len(people) - 1))
    fps = float(fps)
    if fps <= 0.0:
        raise ValueError("Ground MHR Motion fps must be positive")
    sole_tracks, body_height, foot_vertex_counts = _sole_tracks(people, motion_start)
    support = sole_tracks[:, :, 1].min(axis=0)
    ground_height = float(support[0])  # the character stands on the floor in the first frame
    prefix = np.zeros((motion_start + 1, 3))  # no travel before the motion starts, only the height that keeps the soles down
    prefix[:, 1] = ground_height - support[:motion_start + 1]
    sigma = (2.0 if ground_motion_preset == "safe_auto" else 1.0) * fps / 24.0
    camera, camera_available = _camera_track(
        people,
        motion_start,
        settings["resolved"]["camera_translation_cue"],
        sigma,
    )
    grounded = _grounded_frames(
        sole_tracks,
        body_height,
        motion_start,
        settings["resolved"]["contact_lock"],
        camera,
        camera_available,
        [bool(person.get(LEGS_UNSEEN_KEY)) for person in people],
        fps,
    )
    contacts = _contact_masks(
        sole_tracks,
        body_height,
        motion_start,
        settings["resolved"]["contact_lock"],
        fps,
        grounded,
    )
    held = _held_feet(sole_tracks, contacts, camera, camera_available, body_height, fps)
    root = _least_squares_root(
        sole_tracks,
        contacts,
        held,
        grounded,
        camera,
        camera_available,
        ground_height,
        prefix,
        settings["resolved"],
        fps,
    )
    baseline_metrics = _motion_metrics(np.zeros_like(root), sole_tracks, contacts, held, grounded, ground_height, body_height, fps)
    # an impossible horizontal path must not cost the feet their floor, and neither must a jerky height
    for horizontal, vertical in (("solved", "solved"), ("rejected", "solved"), ("rejected", "softened")):
        if horizontal == "rejected":
            root = root * (0.0, 1.0, 0.0)
        if vertical == "softened":
            root[:, 1] = _softened_height(root[:, 1], support, grounded, ground_height, body_height)
        candidate_metrics = _motion_metrics(root, sole_tracks, contacts, held, grounded, ground_height, body_height, fps)
        decision = _accept_candidate(
            ground_motion_preset,
            baseline_metrics,
            candidate_metrics,
            root,
            body_height,
            motion_start,
            _seen_travel(root, held, camera, camera_available),
        )
        if decision["accepted"]:
            break
    report.update({
        "status": "accepted" if decision["accepted"] else "rolled_back",
        "horizontal_root": horizontal,
        "vertical_root": vertical,
        "person_index": int(person_index),
        "fps": fps,
        "body_height_m": body_height,
        "first_motion_frame": motion_start,
        "foot_vertex_counts": foot_vertex_counts,
        "camera_cue_available": camera_available,
        "contact_frames": {"left": int(contacts[0].sum()), "right": int(contacts[1].sum())},
        "airborne_frames": int((~grounded[motion_start:]).sum()),
        "baseline_metrics": baseline_metrics,
        "candidate_metrics": candidate_metrics,
        "decision": decision,
    })
    output = deepcopy(dict(pose_data))
    if decision["accepted"]:
        for frame_index, frame in enumerate(output["frames"]):
            frame[int(person_index)][ROOT_TRANSLATION_KEY] = root[frame_index].astype(np.float32)
    output[GROUNDING_METADATA_KEY] = report
    return output, report


def prepare_pose_data_for_root_export(pose_data):
    applied = any(
        ROOT_TRANSLATION_KEY in person
        for frame in pose_data.get("frames", [])
        for person in frame
    )
    if not applied:
        return pose_data, False
    output = deepcopy(dict(pose_data))
    for frame in output.get("frames", []):
        for person in frame:
            root = person.get(ROOT_TRANSLATION_KEY, np.zeros(3, dtype=np.float32))
            person["pred_cam_t"] = _flip(root)
    return output, True
