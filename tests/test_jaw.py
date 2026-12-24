"""The lower jaw hangs on its joint: it turns about it and slides a little, and nothing more."""
import importlib

import numpy as np
import pytest
from scipy.spatial.transform import Rotation as Rn

CHIN, UPPER, TEETH, EARS = slice(0, 9), slice(9, 18), slice(18, 30), slice(30, 40)


@pytest.fixture
def jaw(merita):
    return importlib.import_module(f"{merita.__name__}.moving_head.jaw")


def head():
    r = np.random.default_rng(1)
    around = lambda middle, n, size: np.array(middle) + r.uniform(-size, size, (n, 3))
    ears = around([0, 0, -0.012], 10, 0.001) * [1, 1, 1] + np.c_[np.tile([-0.09, 0.09], 5), np.zeros((10, 2))]
    points = np.r_[around([0, -0.088, 0.078], 9, 0.006), around([0, -0.03, 0.09], 9, 0.006), around([0, -0.045, 0.08], 12, 0.012), ears]
    of = lambda s: np.isin(np.arange(len(points)), np.arange(len(points))[s])
    return points, dict(chin=of(CHIN), lower_teeth=of(TEETH), ears=of(EARS)), of(CHIN) * 1.0



def opened(jaw, degrees, slide):
    """a jaw that turns and slides on its joint, as the module sees the joint"""
    points, groups, share = head()
    at = jaw.joint(points, groups["ears"], 1.0)
    move = (points - at) @ Rn.from_euler("x", degrees, degrees=True).as_matrix().T + at + slide * jaw.WAY - points
    move[UPPER] = 0
    move[EARS] = 0
    return points, groups, share, move


def test_a_jaw_within_its_reach_is_left_alone(jaw):
    points, groups, share, move = opened(jaw, 18, 0.008)
    out, held = jaw.hold(move[None], points, groups, share, np.eye(3), 1.0)
    assert np.allclose(out, move[None], atol=2e-4) and held[0] < 1e-4


@pytest.mark.parametrize("degrees", [3, 6, 10, 15, 20, 26])
def test_the_teeth_are_on_the_bone_however_far_the_mouth_is_open(jaw, degrees):
    points, groups, share, move = opened(jaw, degrees, 0.0004 * degrees)
    true = move[TEETH].copy()
    move[TEETH] *= 0.5  # the head model lets them lag behind
    out = jaw.hold(move[None], points, groups, share, np.eye(3), 1.0)[0][0]
    assert np.abs(out[TEETH] - true).max() < 5e-4


def test_pressed_lips_do_not_push_the_lower_teeth_into_the_upper_ones(jaw):
    """a muscle lifts the skin of the chin, the bone stays where the teeth meet"""
    points, groups, share, _ = opened(jaw, 0, 0)
    move = np.zeros_like(points)
    move[CHIN] = move[TEETH] = [0, 0.005, 0.001]
    out = jaw.hold(move[None], points, groups, share, np.eye(3), 1.0)[0][0]
    assert np.abs(out[TEETH]).max() < 5e-4
    assert np.allclose(out[CHIN], move[CHIN], atol=1e-4)


def test_a_half_open_jaw_is_not_pushed_forward(jaw):
    """the joint slides as the mouth opens: not much at 8 degrees"""
    points, groups, share, move = opened(jaw, 8, 0.015)
    out, held = jaw.hold(move[None], points, groups, share, np.eye(3), 1.0)
    assert held[0] > 0.003 and out[0][TEETH][:, 2].mean() < move[TEETH][:, 2].mean() - 0.003


def test_a_chin_pulled_off_its_joint_comes_back(jaw):
    points, groups, share, move = opened(jaw, 22, 0.030)
    out, held = jaw.hold(move[None], points, groups, share, np.eye(3), 1.0)
    at = jaw.joint(points, groups["ears"], 1.0)
    chin, moved = points[CHIN].mean(0), (points + out[0])[CHIN].mean(0)
    length = np.linalg.norm((chin - at)[1:])
    slides = np.linspace(0, jaw.SLIDE, 200)[:, None] * jaw.WAY
    assert np.abs(np.linalg.norm((moved - at - slides)[:, 1:], axis=1) - length).min() < 2e-4
    assert held[0] > 0.005
    assert (out[0][UPPER] == 0).all() and (out[0][EARS] == 0).all()


def test_the_lower_teeth_go_with_the_chin_in_one_piece(jaw):
    points, groups, share, move = opened(jaw, 22, 0.030)
    move[TEETH] *= 0.6  # they lag behind
    out = jaw.hold(move[None], points, groups, share, np.eye(3), 1.0)[0][0]
    distance = lambda p: np.linalg.norm(p[:, None] - p[None], axis=2)
    both = np.r_[np.arange(40)[TEETH], np.arange(40)[CHIN]]
    after = (points + out)[both]
    assert np.abs(distance(after[:12]) - distance(points[TEETH])).max() < 1e-5
    middle = lambda p: np.linalg.norm(p[:12].mean(0) - p[12:].mean(0))
    assert abs(middle(after) - middle(points[both])) < 1e-3


def test_the_lower_lip_keeps_its_height_and_stays_before_the_teeth(jaw):
    """the clip shows from the front how low the lip is, but not how far back"""
    points, groups, share, move = opened(jaw, 22, 0.030)
    lip = np.array([[x, -0.046, 0.088] for x in np.linspace(-0.015, 0.015, 7)])
    at = jaw.joint(points, groups["ears"], 1.0)
    bone = (lip - at) @ Rn.from_euler("x", 22, degrees=True).as_matrix().T + at + 0.030 * jaw.WAY - lip
    pulled = bone + [0, -0.004, -0.012]  # pulled down by its muscle, and followed much too far back
    points, move, share = np.r_[points, lip], np.r_[move, pulled], np.r_[share, np.ones(7)]
    groups = {k: np.r_[g, np.zeros(7, bool)] for k, g in groups.items()}
    groups["lower_lip"] = np.arange(len(points)) >= 40
    out, held = jaw.hold(move[None], points, groups, share, np.eye(3), 1.0)
    after = points + out[0]
    assert held[0] > 0.005
    assert np.abs(after[40:, 1] - (points + move)[40:, 1]).max() < 1e-3
    rest = points[40:, 2].mean() - points[TEETH][:, 2].max()
    assert after[40:, 2].mean() > after[TEETH][:, 2].max() + rest - jaw.THIN - 0.003
    without = {k: g for k, g in groups.items() if k != "lower_lip"}
    chin = lambda g: jaw.hold(move[None], points, g, share, np.eye(3), 1.0)[0][0][CHIN]
    assert np.allclose(chin(groups), chin(without), atol=1.5e-3)


def test_only_the_lower_face_goes_with_the_jaw(jaw, merita):
    """whatever else moves in an open mouth (brows, lids) stays out of it: the share comes from the pure movement of the jaw"""
    move = np.zeros((5, 3))
    move[0], move[1], move[2] = [0, -0.02, -0.015], [0, -0.01, -0.0075], [0, 0.004, 0.001]
    share = jaw.carried(move, np.arange(5) == 0)
    assert share[0] == 1 and 0.4 < share[1] < 0.6 and (share[2:] == 0).all()
    import inspect
    build = importlib.import_module(f"{merita.__name__}.moving_head.face_build")
    assert "jaw_drop" in inspect.getsource(build.build_face)


def test_the_jaw_moves_without_a_jump(jaw):
    moves = np.stack([opened(jaw, a, a * 0.0013)[3] for a in np.linspace(0, 30, 121)])
    points, groups, share, _ = opened(jaw, 0, 0)
    moves[:, TEETH] *= 0.6
    out, _ = jaw.hold(moves, points, groups, share, np.eye(3), 1.0)
    length = np.linalg.norm((points + out)[:, TEETH].mean(1) - (points + out)[:, CHIN].mean(1), axis=1)
    assert np.abs(np.diff(length)).max() < 4e-4
    step = lambda d, s: np.linalg.norm(np.diff(d[:, s].mean(1), axis=0), axis=1)
    assert step(out, CHIN).max() < 1.5 * step(moves, CHIN).max() and step(out, TEETH).max() < 2 * step(moves, TEETH).max()


def test_a_tilted_and_smaller_head_is_treated_the_same(jaw):
    points, groups, share, move = opened(jaw, 22, 0.030)
    Q, k = Rn.from_euler("xz", [12, 3], degrees=True).as_matrix(), 0.9
    a = jaw.hold(move[None], points, groups, share, np.eye(3), 1.0)[0][0]
    b = jaw.hold(k * move[None] @ Q.T, k * points @ Q.T, groups, share, Q, k)[0][0]
    assert np.allclose(k * a @ Q.T, b, atol=1e-5)
