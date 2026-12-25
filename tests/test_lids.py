"""The lids open and close as a share of the opening the eye has at rest."""
import importlib

import numpy as np
import pytest
from scipy.spatial.transform import Rotation as Rn


@pytest.fixture
def lids(merita):
    return importlib.import_module(f"{merita.__name__}.moving_head.lids")


def eyes(opening=0.006):
    """two eyes at 32 mm from the middle: eyeball, iris, the edges of both lids on it, brow and cheek; x to the side, y up, z forward"""
    points, kind, side = [], [], []
    for eye, x in enumerate((0.032, -0.032)):
        across = np.linspace(-0.009, 0.009, 13)
        for name, y, z in (("upper", opening / 2, 0.0), ("lower", -opening / 2, 0.0), ("brow", 0.018, 0.004), ("cheek", -0.018, 0.002), ("ball", opening / 2, -0.0005), ("ball", -opening / 2, -0.0005)):
            points += [[x + a, y, z] for a in across]
            kind += [name] * len(across)
            side += [eye] * len(across)
        points += [[x + a, b, -0.0005] for a in (-0.001, 0.001) for b in (-0.001, 0.001)]
        kind += ["iris"] * 4
        side += [eye] * 4
    points, kind, side = np.array(points), np.array(kind), np.array(side)
    ball = np.isin(kind, ("ball", "iris"))
    groups = dict(left_eye=ball & (side == 0), right_eye=ball & (side == 1), irises=kind == "iris", skin_exterior=~ball, eyes=ball)
    shut = np.zeros((2, len(points), 3))  # the whole closing of a lid of the head model: 6 mm, most of it by the upper lid
    for eye in range(2):
        shut[eye, (kind == "upper") & (side == eye), 1] = -0.005
        shut[eye, (kind == "lower") & (side == eye), 1] = 0.001
    return points, kind, side, groups, shut


def closing(kind, side, eye, far):
    """(T, N, 3) the lids of one eye come together by far (T), in metres as the clip gives them"""
    move = np.zeros((len(far), len(kind), 3))
    move[:, (kind == "upper") & (side == eye), 1] = -np.asarray(far)[:, None] * 0.8
    move[:, (kind == "lower") & (side == eye), 1] = np.asarray(far)[:, None] * 0.2
    return move


def gap(lids, points, groups, moves, eye):
    return lids.opening(points + moves, lids.sides(points, groups)[eye])


def followed(lids, points, groups, moves, shut, share, R=np.eye(3), size=1.0, template=None):
    return lids.follow(moves.copy(), points, lids.sides(points if template is None else template, groups), shut, R, size, np.asarray(share, float))


@pytest.mark.parametrize("wide", [0.0045, 0.006, 0.008])
def test_an_eye_is_open_as_far_as_that_of_the_actor(lids, wide):
    """the clip moves the lids by millimetres of the actor's eyes, which are 6.5 mm open: narrower eyes shut in a squint, wider ones do not shut in a blink"""
    points, kind, side, groups, shut = eyes(wide)
    share = np.array([1.0, 0.7, 0.38, 0.2, 0.0])
    moves = closing(kind, side, 0, 0.0065 * (1 - share))
    out = followed(lids, points, groups, moves, shut, np.c_[share, np.ones(5)])
    left = gap(lids, points, groups, out, 0)
    assert np.allclose(left[:4], (wide + lids.ROUND) * share[:4] - lids.ROUND, atol=1e-5) and left[3] > 0.0005  # a fifth of 4.5 mm is still a slit
    assert np.isclose(left[4], -lids.OVER, atol=1e-5)  # shut: the upper lid over the lower one, no more
    assert np.abs(out - moves)[:, side == 1].max() == 0  # the other eye is not touched: a wink stays a wink
    assert np.abs(out - moves)[:, np.isin(kind, ("brow", "cheek", "ball", "iris"))].max() == 0


def test_eyes_that_are_opened_wide_stay_as_they_were_followed(lids):
    points, kind, side, groups, shut = eyes()
    moves = closing(kind, side, 0, np.array([-0.002, 0.0003]))
    out = followed(lids, points, groups, moves, shut, [[1.4, 1.4], [1.0, 1.0]])
    assert np.abs(out - moves).max() == 0


def test_nothing_jumps_while_an_eye_shuts(lids):
    points, kind, side, groups, shut = eyes()
    share = np.linspace(1.1, -0.1, 121)
    out = followed(lids, points, groups, closing(kind, side, 0, 0.006 * (1 - share)), shut, np.c_[share, np.ones(121)])
    left = gap(lids, points, groups, out, 0)
    assert (np.diff(left) < 1e-6).all() and np.abs(np.diff(left)).max() < 0.0003


def test_a_tilted_and_smaller_head_gets_the_same_lids(lids):
    points, kind, side, groups, shut = eyes(0.0045)
    moves, share = closing(kind, side, 0, np.array([0.004, 0.0065])), [[0.4, 1.0], [0.0, 1.0]]
    plain = followed(lids, points, groups, moves, shut, share)
    Q, k = Rn.from_euler("xyz", [12, -20, 5], degrees=True).as_matrix(), 0.8
    out = followed(lids, k * points @ Q.T, groups, k * moves @ Q.T, k * shut @ Q.T, share, Q, k, points)
    assert np.allclose(out, k * plain @ Q.T, atol=1e-7)


def test_marks_on_shut_lids_are_read_as_shut(lids):
    """the marks of the detector do not come together: 0.2 is shut. A squint is as open as it reads: taken off there too, the gap would shut the eye of an actor who still looks"""
    marks = np.repeat(np.array([[1.0, 1.0], [0.35, 0.45], [0.2, 0.3], [1.3, 1.2], [1.0, 1.0]]), 12, 0)  # nothing is quick here
    read = lids.read(marks)[::12]
    assert np.allclose(read[[0, 3, 4]], marks[::12][[0, 3, 4]]) and np.allclose(read[2], [0, 0.2]) and np.allclose(read[1], [0.3, 0.45])
    rising = lids.read(np.repeat(np.linspace(0, 1, 400)[:, None], 2, 1))[:, 0]
    assert (np.diff(rising) > 0).all() and np.diff(rising).max() < 0.006  # no step on the way


def test_the_lids_of_a_blink_meet(lids):
    """on some faces the marks read 0.4 when the lids are shut. Lids that go down and up again in a moment were shut; a slow squint that reads as much is one"""
    marks = np.ones((60, 2))
    marks[20:25] = np.array([0.72, 0.45, 0.4, 0.5, 0.8])[:, None]
    marks[24, 1] = marks[20, 1] = 1.0
    marks[21:24, 1] = 0.9  # the other eye stays open
    read = lids.read(marks)
    assert np.isclose(read[22, 0], 0) and (read[21:24, 0] < 0.3).all() and np.allclose(read[:, 1], marks[:, 1])
    slow = np.ones((60, 2))
    slow[20:40] = 0.4
    assert np.allclose(lids.read(slow)[20:40], 0.4)
