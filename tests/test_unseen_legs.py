"""Legs outside the picture stand as in the rest pose; what the camera saw stays."""
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation as Rn

from mhr_binding.grounding import LEGS_UNSEEN_KEY
from mhr_binding.unseen_legs import stand_on_unseen_legs, unseen_legs

PARENTS = np.array([-1, 0, 1, 2, 3, 4, 4, 6, 7] + [1] * 9 + [1, 18, 19, 20, 20, 22, 23])
OFFSET = np.zeros((25, 3))
OFFSET[1] = (0, 0.95, 0)
for hip, side in ((2, 0.09), (18, -0.09)):
    OFFSET[hip], OFFSET[hip + 1], OFFSET[hip + 2] = (side, -0.05, 0), (0, -0.42, 0), (0, -0.41, 0)
    OFFSET[hip + 3], OFFSET[hip + 4], OFFSET[hip + 5], OFFSET[hip + 6] = (0, -0.03, 0), (0, -0.07, -0.05), (0, 0, 0.15), (0, 0, 0.06)
OFFSET[9] = (0, 0.4, 0)
RIG = SimpleNamespace(parents=PARENTS, lbs_joints=np.arange(25)[:, None], lbs_weights=np.ones((25, 1)))
FLIP = np.array([1.0, -1, -1])
SIZE = [1000, 800]


def person(pelvis=(0, 0, 0), left=(0, 0), right=(0, 0), knee_y=700.0, ankle_y=900.0):
    """pelvis: turn (x, y, z), left and right: bend of hip and knee, all in degrees; every joint carries one point of the surface 5 cm before it"""
    local = np.repeat(np.eye(3)[None], 25, 0)
    local[1] = Rn.from_euler("yxz", (pelvis[1], pelvis[0], pelvis[2]), degrees=True).as_matrix()
    for hip, (a, b) in ((2, left), (18, right)):
        local[hip], local[hip + 1] = (Rn.from_euler("x", q, degrees=True).as_matrix() for q in (a, b))
    turn, place = np.zeros((25, 3, 3)), np.zeros((25, 3))
    for j, p in enumerate(PARENTS):
        turn[j] = local[j] if p < 0 else turn[p] @ local[j]
        place[j] = OFFSET[j] if p < 0 else place[p] + turn[p] @ OFFSET[j]
    marks = np.full((70, 2), 100.0)
    marks[[11, 12], 1], marks[[13, 14], 1] = knee_y, ankle_y
    return {"pred_global_rots": turn, "pred_joint_coords": place * FLIP, "pred_vertices": (place + turn @ [0, 0, 0.05]) * FLIP, "pred_keypoints_2d": marks}


def clip(people):
    return {"frames": [[p] for p in people], "image_size": SIZE}


def test_a_leg_is_unseen_only_when_knee_and_ankle_are_both_outside():
    one_side = person(knee_y=1300, ankle_y=1700)
    one_side["pred_keypoints_2d"][[12, 14], 1] = 500
    unseen = unseen_legs([person(), person(knee_y=900, ankle_y=1200), person(knee_y=1300, ankle_y=1700), one_side], SIZE)
    assert unseen.tolist() == [[False, False, True, True], [False, False, True, False]]


def test_seen_legs_stay_exactly_as_they_are():
    motion = clip([person((5, 20, 0), (-60, 90), (10, 0)) for _ in range(6)])
    out, report = stand_on_unseen_legs(motion, clip([person()]), RIG)
    assert report["frames"] == {"left": 0, "right": 0}
    for a, b in zip(motion["frames"], out["frames"]):
        for key in a[0]:
            np.testing.assert_array_equal(a[0][key], b[0][key])


def test_a_leg_leaves_the_picture_over_the_same_time_at_every_frame_rate():
    def knees(times, fps):
        people = [person((0, 0, 0), (-60, 90), (-60, 90), 700.0 if t < 0.5 else 1500.0, 900.0 if t < 0.5 else 2000.0) for t in times]
        out = stand_on_unseen_legs(clip(people), clip([person()]), RIG, fps=fps)[0]
        return np.array([frame[0]["pred_joint_coords"][3] for frame in out["frames"]])

    slow, fast = knees(np.arange(24) / 24, 24.0), knees(np.arange(48) / 48, 48.0)
    assert np.abs(slow - fast[::2]).max() < 0.03 and np.abs(np.diff(fast, axis=0)).max() < 0.75 * np.abs(np.diff(slow, axis=0)).max()


def test_unseen_legs_stand_below_the_hips_and_face_where_the_body_faces():
    guess = [person((25, 40, 6), (-70 - 5 * i, 110), (30, 10 * i), 1500, 2000) for i in range(8)]
    out, report = stand_on_unseen_legs(clip(guess), clip([person()]), RIG)
    assert report["frames"] == {"left": 8, "right": 8}
    assert all(f[0][LEGS_UNSEEN_KEY] for f in out["frames"])
    ahead = Rn.from_euler("y", 40, degrees=True).as_matrix() @ [0, 0, 1]
    for before, after in zip(guess, (f[0] for f in out["frames"])):
        joints, surface = after["pred_joint_coords"] * FLIP, after["pred_vertices"] * FLIP
        for hip in (2, 18):
            np.testing.assert_allclose(joints[hip + 2] - joints[hip], (0, -0.83, 0), atol=0.012)  # straight down
            toes = joints[hip + 6] - joints[hip + 2]
            assert abs(toes[1] + 0.07) < 0.012 and np.dot(toes / np.linalg.norm(toes), ahead) > 0.8
            np.testing.assert_allclose(np.linalg.norm(surface[hip + 6] - joints[hip + 6]), 0.05, atol=1e-6)  # the surface follows
        body = [j for j in range(18) if j < 2 or j > 8]
        for key in ("pred_joint_coords", "pred_vertices", "pred_global_rots"):
            np.testing.assert_array_equal(np.asarray(after[key])[body], np.asarray(before[key])[body])


def test_the_change_is_gradual_when_the_legs_leave_the_picture():
    people = [person((0, 0, 0), (-60, 60), (-60, 60), *((700, 900) if i < 20 else (1500, 2000))) for i in range(40)]
    out, _ = stand_on_unseen_legs(clip(people), clip([person()]), RIG)
    foot = np.array([f[0]["pred_joint_coords"][4] for f in out["frames"]])
    step = np.linalg.norm(np.diff(foot, axis=0), axis=1)
    assert np.linalg.norm(foot[-1] - foot[0]) > 0.3 and step.max() < 0.12
    np.testing.assert_allclose(foot[5], people[5]["pred_joint_coords"][4], atol=1e-3)


def test_poses_without_picture_size_or_marks_are_left_alone():
    guess = person((0, 0, 0), (-60, 90), (0, 0), 1500, 2000)
    motion = {"frames": [[guess]]}
    out, report = stand_on_unseen_legs(motion, clip([person()]), RIG)
    assert report["frames"] == {"left": 0, "right": 0}
    np.testing.assert_array_equal(out["frames"][0][0]["pred_vertices"], guess["pred_vertices"])


def test_standing_feet_do_not_follow_every_twist_of_the_hips():
    twist = 25 * np.sin(np.arange(49) * 2 * np.pi / 8)  # whole twists
    out, _ = stand_on_unseen_legs(clip([person((0, 30 + a, 0), knee_y=1500, ankle_y=2000) for a in twist]), clip([person()]), RIG)
    foot = np.array([f[0]["pred_global_rots"][4] for f in out["frames"]]) @ [0, 0, 1]
    heading = np.degrees(np.arctan2(foot[:, 0], foot[:, 2]))[8:-8]
    assert np.abs(heading - 30).max() < 3
