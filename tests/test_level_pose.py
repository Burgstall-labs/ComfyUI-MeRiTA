"""Which frames tell how the camera was tilted."""
import importlib

import numpy as np
import pytest


@pytest.fixture
def level(merita):
    return importlib.import_module(f"{merita.__name__}.mhr_binding.level_pose")


def body(knee=0.0, hip=0.0, tilt=0.0):
    """side view of a person: shoulders, hips, knees, ankles; y down, as in the camera. knee, hip: bend, tilt: of the whole picture, in degrees"""
    d = lambda a: np.array([0, -np.cos(np.radians(a)), np.sin(np.radians(a))])
    ankle = np.zeros(3)
    points = np.zeros((70, 3))
    knees = ankle + 0.42 * d(tilt)
    hips = knees + 0.42 * d(tilt - knee)
    shoulders = hips + 0.5 * d(tilt - knee + hip)
    for (a, b), p in (((5, 6), shoulders), ((9, 10), hips), ((11, 12), knees), ((13, 14), ankle)):
        points[a], points[b] = p - [0.1, 0, 0], p + [0.1, 0, 0]
    return points


def angle(axis):
    return np.degrees(np.arccos(np.clip(-axis[1] / np.linalg.norm(axis), -1, 1)))


def test_a_small_lean_is_taken_from_the_whole_clip(level):
    clip = [body(tilt=8 + 0.1 * i) for i in range(10)]
    axis, why = level.clip_axis(clip)
    assert why is None and abs(angle(axis) - 8.45) < 0.2


def test_sitting_is_not_a_tilted_camera(level):
    """the feet of a seated person are before the shoulders"""
    sitting = [body(knee=95, hip=85) for _ in range(20)]
    assert angle(level.body_axis(sitting[0])) > 15
    axis, why = level.clip_axis(sitting)
    assert axis is None and "upright" in why


def test_the_upright_frames_of_a_seated_clip_decide(level):
    axis, why = level.clip_axis([body(knee=95, hip=85, tilt=4) for _ in range(20)] + [body(tilt=4) for _ in range(6)])
    assert why is None and abs(angle(axis) - 4) < 0.2


def test_a_steep_camera_is_levelled_when_the_person_stands(level):
    axis, why = level.clip_axis([body(tilt=30) for _ in range(20)])
    assert why is None and abs(angle(axis) - 30) < 0.2


def test_frames_without_a_person_are_named(level):
    with pytest.raises(ValueError, match="frames 1, 3"):
        level.level_pose_to_gravity(None, {"frames": [[{"pred_keypoints_3d": body()}], [], [{"pred_keypoints_3d": body()}], []]})
