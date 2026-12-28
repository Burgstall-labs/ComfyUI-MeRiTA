from copy import deepcopy

import numpy as np
import pytest

from mhr_binding.grounding import (
    GROUNDING_METADATA_KEY,
    LEGS_UNSEEN_KEY,
    ROOT_TRANSLATION_KEY,
    _seen_travel,
    prepare_pose_data_for_root_export,
    solve_ground_motion,
)


def _flip(values):
    result = np.asarray(values, dtype=np.float32).copy()
    result[..., 1:] *= -1.0
    return result


ANKLES = (4, 20)  # l_foot, r_foot of the MHR skeleton


def _mhr_like_joints():
    """MHR skeleton stub. Joints 13 and 14 are twist joints at the left hip, as in the real rig, not ankles."""
    joints = np.zeros((127, 3), dtype=np.float32)
    joints[1] = (0.0, 0.92, 0.0)
    joints[13] = (0.09, 0.90, 0.0)
    joints[14] = (0.10, 0.80, 0.01)
    return joints


def _standing_pose(sole_heights, camera_heights=None, first_motion_frame=5):
    """Pelvis-relative pose of a person standing in place. sole_heights (frames, 2): how far each sole is pulled up
    toward the pelvis. camera_heights (frames,): height of the pelvis in the camera frame, None for a fixed camera value."""
    sole_heights = np.asarray(sole_heights, dtype=np.float64)
    frames = []
    for frame_index, heights in enumerate(sole_heights):
        joints = _mhr_like_joints()
        vertices = []
        for side, side_x in enumerate((0.12, -0.12)):
            joints[ANKLES[side]] = (side_x, heights[side] + 0.06, 0.0)
            for across in range(6):
                for forward in range(5):
                    vertices.append((side_x + (across - 2.5) * 0.012, heights[side], (forward - 2) * 0.025))
        for y in np.linspace(0.55, 1.0, 10):  # hips and thighs: the surface around joints 13 and 14
            vertices.extend((x, y, 0.05) for x in np.linspace(-0.17, 0.17, 8))
        vertices.extend((0.0, y, 0.0) for y in np.linspace(1.0, 1.8, 20))
        camera_y = 0.0 if camera_heights is None else camera_heights[frame_index]
        frames.append([{
            "pred_global_rots": np.repeat(np.eye(3, dtype=np.float32)[None], len(joints), axis=0),
            "pred_joint_coords": _flip(joints),
            "pred_vertices": _flip(vertices),
            "pred_cam_t": _flip((0.0, camera_y, 4.0)),
        }])
    return {"frames": frames, "merita_bridge": {"first_motion_frame": first_motion_frame}}


def _bump(frame_count, start, end, height):
    frames = np.arange(frame_count)
    return height * np.sin(np.pi * np.clip((frames - start) / (end - start), 0.0, 1.0)) ** 2


def _root(grounded):
    return np.array([frame[0].get(ROOT_TRANSLATION_KEY, np.zeros(3)) for frame in grounded["frames"]])  # rolled back: no root


def _world_soles(grounded, sole_heights):
    return np.asarray(sole_heights) + _root(grounded)[:, 1:2]


def _slide_left_foot(pose, offsets):
    for frame, offset in zip(pose["frames"], offsets.astype(np.float32)):
        frame[0]["pred_vertices"][:30, 0] += offset
        frame[0]["pred_joint_coords"][ANKLES[0], 0] += offset


def _walking_pose(frame_count=84, first_motion_frame=5, camera_scale=1.0, step=0.006):
    frames = []
    anchors = [-0.12, 0.12]
    previous_contacts = [False, False]
    for frame_index in range(frame_count):
        root_x = max(0.0, (frame_index - first_motion_frame) * step)
        phase = max(0, frame_index - first_motion_frame) % 24
        contacts = [phase < 15 or phase >= 23, phase >= 11]
        vertices = []
        joints = _mhr_like_joints()
        for side, side_x in enumerate((-0.12, 0.12)):
            if frame_index == 0 or (contacts[side] and (frame_index == first_motion_frame or not previous_contacts[side])):
                anchors[side] = root_x + side_x
            x = anchors[side] - root_x if contacts[side] else side_x
            y = 0.0 if contacts[side] else 0.1 * np.sin(np.pi * (phase % 12) / 12) + 0.03
            joints[ANKLES[side]] = (x, y + 0.06, 0.0)
            for across in range(6):
                for forward in range(5):
                    vertices.append((x + (across - 2.5) * 0.012, y, (forward - 2) * 0.025))
        previous_contacts = contacts
        vertices.extend((0.0, y, 0.0) for y in np.linspace(0.15, 1.8, 30))
        person = {
            "pred_global_rots": np.repeat(np.eye(3, dtype=np.float32)[None], len(joints), axis=0),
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


def _twice_as_many_frames(pose):
    """the same motion filmed at twice the frame rate"""
    people = [frame[0] for frame in pose["frames"]]
    between = [{k: (a[k] + b[k]) / 2 for k in a} for a, b in zip(people, people[1:])]
    frames = [[p] for pair in zip(people, between) for p in pair] + [[people[-1]]]
    return {"frames": frames, "merita_bridge": {"first_motion_frame": 2 * pose["merita_bridge"]["first_motion_frame"]}}


@pytest.mark.parametrize("contact_lock", ["preset", "strong"])
def test_the_frame_rate_of_the_video_does_not_change_the_motion(contact_lock):
    pose = _walking_pose()
    for t, frame in enumerate(pose["frames"][20:]):  # the camera guess trembles from frame to frame
        frame[0]["pred_cam_t"] = frame[0]["pred_cam_t"] + np.array([0.0, 0.0, 0.03 * np.sin(2.0 * t)], np.float32)
    slow, fast = solve_ground_motion(pose, fps=24.0, contact_lock=contact_lock)[0], solve_ground_motion(_twice_as_many_frames(pose), fps=48.0, contact_lock=contact_lock)[0]
    assert np.abs(_root(slow) - _root(fast)[::2]).max() < 0.006


def test_a_long_walk_keeps_its_travel_when_feet_and_camera_agree():
    """5 m at walking speed is no error of the solver"""
    pose = _walking_pose(frame_count=205, step=0.025)
    grounded, report = solve_ground_motion(pose, fps=24.0)
    assert report["horizontal_root"] == "solved"
    assert 4.5 < grounded["frames"][-1][0][ROOT_TRANSLATION_KEY][0] < 5.5


def test_a_way_that_only_the_camera_has_seen_is_not_believed():
    """no foot on the floor: the solver follows the camera there, so that the two agree proves nothing"""
    camera = np.zeros((200, 3))
    camera[:, 2] = 6 * np.clip((np.arange(200) - 75) / 65, 0, 1)
    held = np.ones((2, 200), bool)
    assert _seen_travel(camera, held, camera, True)
    held[:, 70:145] = False
    assert not _seen_travel(camera, held, camera, True)


def test_a_long_walk_that_the_camera_tells_otherwise_is_not_believed():
    pose = _walking_pose(frame_count=205, step=0.025, camera_scale=0.6)
    assert solve_ground_motion(pose, fps=24.0)[1]["horizontal_root"] == "rejected"


def test_a_clip_that_begins_crouched_is_measured_by_the_standing_rest_pose():
    pose = _walking_pose()
    for frame in pose["frames"][5:]:
        frame[0]["pred_vertices"][60:, 1] *= 0.4
    assert abs(solve_ground_motion(pose, fps=24.0)[1]["body_height_m"] - 1.8) < 0.05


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


def test_soles_are_measured_at_the_feet():
    pose = _standing_pose(np.zeros((40, 2)))

    _, report = solve_ground_motion(pose, fps=24.0)

    assert abs(report["baseline_metrics"]["ground_height_m"]) < 1e-3
    assert report["foot_vertex_counts"] == [30, 30]


@pytest.mark.parametrize("camera_sees_the_pelvis_drop", [True, False])
def test_planted_feet_stay_on_the_floor_through_a_squat(camera_sees_the_pelvis_drop):
    # Both soles come 25 cm closer to the pelvis and go back: a squat when the pelvis drops, as here.
    depth = _bump(90, 20, 70, 0.25)
    sole_heights = np.stack([depth, depth], axis=1)
    pose = _standing_pose(sole_heights, -depth if camera_sees_the_pelvis_drop else None)

    grounded, report = solve_ground_motion(pose, fps=24.0)

    assert report["status"] == "accepted"
    assert np.abs(_world_soles(grounded, sole_heights)).max() < 0.01
    assert report["contact_frames"] == {"left": 85, "right": 85}
    assert report["candidate_metrics"]["max_floating_m"] < 0.01


def test_a_jump_with_tucked_legs_is_not_pulled_down_to_the_floor():
    tuck = _bump(90, 30, 46, 0.2)
    sole_heights = np.stack([tuck, tuck], axis=1)
    pose = _standing_pose(sole_heights, _bump(90, 28, 48, 0.35))

    grounded, report = solve_ground_motion(pose, fps=24.0)

    assert report["airborne_frames"] >= 8
    assert _world_soles(grounded, sole_heights)[38].min() > 0.1
    assert np.abs(_world_soles(grounded, sole_heights)[[10, 80]]).max() < 0.01


def test_a_raised_foot_does_not_lift_the_standing_foot():
    raised = _bump(90, 20, 70, 0.3)
    sole_heights = np.stack([raised, np.zeros(90)], axis=1)
    pose = _standing_pose(sole_heights)

    grounded, report = solve_ground_motion(pose, fps=24.0)

    world = _world_soles(grounded, sole_heights)
    assert np.abs(world[:, 1]).max() < 0.01
    assert world[45, 0] > 0.25
    assert report["contact_frames"]["right"] == 85
    assert report["contact_frames"]["left"] < 60


def test_a_side_step_moves_only_the_stepping_foot():
    # The left foot slides 25 cm along the floor in half a second and back; the pelvis stays over the right foot.
    step = np.zeros(90)
    step[20:32], step[32:60], step[60:72] = np.linspace(0, .25, 12), .25, np.linspace(.25, 0, 12)
    pose = _standing_pose(np.zeros((90, 2)), np.zeros(90))
    _slide_left_foot(pose, step)

    grounded, report = solve_ground_motion(pose, fps=24.0)

    root_x = _root(grounded)[:, 0]
    assert np.abs(root_x).max() < 0.01
    assert np.ptp(step + root_x) > 0.24
    assert report["contact_frames"] == {"left": 85, "right": 85}


def test_a_rejected_horizontal_root_keeps_the_feet_on_the_floor():
    # Without a camera cue both feet stay locked and share jumps of 60 cm, which no body can follow.
    depth = _bump(90, 20, 70, 0.25)
    pose = _standing_pose(np.stack([depth, depth], axis=1))
    for frame in pose["frames"]:
        del frame[0]["pred_cam_t"]
    _slide_left_foot(pose, np.where(np.arange(90) // 8 % 2, 0.6, 0.0))

    grounded, report = solve_ground_motion(pose, fps=24.0)

    assert report["status"] == "accepted" and report["horizontal_root"] == "rejected"
    root = _root(grounded)
    assert not root[:, [0, 2]].any()
    assert np.abs(depth + root[:, 1]).max() < 0.01


def test_the_feet_stay_on_the_floor_while_the_rest_pose_turns_into_the_motion():
    # The legs straighten by 3 cm during the transition, so a locked pelvis would push the feet through the floor or leave them above it.
    reach = -0.03 * np.clip(np.arange(90) / 20.0, 0.0, 1.0)
    pose = _standing_pose(np.stack([reach, reach], axis=1), first_motion_frame=20)

    grounded, report = solve_ground_motion(pose, fps=24.0)

    assert report["status"] == "accepted"
    root = _root(grounded)
    np.testing.assert_allclose(root[0], 0.0, atol=1e-7)
    assert np.abs(reach + root[:, 1]).max() < 0.002
    assert not root[:21, [0, 2]].any()


def test_quick_dance_steps_keep_the_lower_foot_on_the_floor():
    # each foot is down for two frames only, too short for a contact; the body goes down and up with the beat
    frames, start = 60, 5
    beat = np.maximum(np.arange(frames) - start, 0)
    crouch = 0.06 * np.sin(np.pi * beat / 8) ** 2
    lift = 0.09 * ((beat // 2)[:, None] % 2 == [0, 1]) * (np.arange(frames) > start)[:, None]
    soles = lift + crouch[:, None]
    pose = _standing_pose(soles, camera_heights=-crouch)

    grounded, report = solve_ground_motion(pose, fps=24.0)

    assert report["status"] == "accepted", report["decision"]
    lowest = _world_soles(grounded, soles).min(axis=1)
    assert np.abs(lowest[start:] - lowest[0]).max() <= 0.01 * report["body_height_m"]  # the solver's own limit


def test_a_moving_camera_is_no_jump_when_the_legs_are_unseen():
    soles, camera = np.zeros((60, 2)), _bump(60, 15, 45, 0.25)
    pose = _standing_pose(soles, camera_heights=camera)
    assert solve_ground_motion(pose, fps=24.0)[1]["airborne_frames"] > 10  # with legs in the picture this is a jump
    for frame in pose["frames"][5:]:
        frame[0][LEGS_UNSEEN_KEY] = True

    grounded, report = solve_ground_motion(pose, fps=24.0)

    assert report["airborne_frames"] == 0
    assert np.abs(_world_soles(grounded, soles)).max() < 0.002


def test_a_jerky_height_of_the_floor_foot_does_not_cost_the_feet_their_floor():
    # A deep fighting stance; during a fast spin the measured sole jumps by 3 cm from frame to frame.
    depth = _bump(120, 20, 90, 0.25)
    depth[45:57] += 0.015 * (-1.0) ** np.arange(12)
    soles = np.stack([depth, depth], axis=1)
    pose = _standing_pose(soles, camera_heights=-depth)

    grounded, report = solve_ground_motion(pose, fps=24.0)

    assert report["status"] == "accepted", report["decision"]
    assert report["vertical_root"] == "softened"
    lowest = _world_soles(grounded, soles).min(axis=1)
    assert lowest.min() > -0.001 and lowest.max() <= 0.01 * report["body_height_m"]  # the solver's own limits
    assert np.abs(lowest[70:]).max() < 0.01


def test_a_softened_height_leaves_a_jump_alone():
    tuck = _bump(120, 30, 46, 0.2)
    shake = np.zeros(120)
    shake[70:82] = 0.015 * (1 + (-1.0) ** np.arange(12))
    soles = np.stack([tuck + shake, tuck + shake], axis=1)
    pose = _standing_pose(soles, _bump(120, 28, 48, 0.35) - shake)

    grounded, report = solve_ground_motion(pose, fps=24.0)

    assert report["status"] == "accepted" and report["vertical_root"] == "softened", report["decision"]
    assert report["airborne_frames"] >= 8
    assert _world_soles(grounded, soles)[38].min() > 0.1
