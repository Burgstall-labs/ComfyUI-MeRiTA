"""The hem of the new face stays under the generated skin."""
import importlib

import numpy as np


def test_the_hem_goes_under_the_skin_that_faces_the_same_way(merita):
    seam = importlib.import_module(f"{merita.__name__}.moving_head.seam")
    x, y = np.meshgrid(np.arange(20) * 0.002, np.arange(20) * 0.002)
    skin = np.stack((x.ravel(), y.ravel(), 0 * x.ravel()), 1)
    up, down = np.tile([0.0, 0, 1], (400, 1)), np.tile([0.0, 0, -1], (400, 1))
    shell = skin - [0, 0, 0.004]
    points = np.array([[0.019, 0.019, 0.002], [0.019, 0.019, -0.0005], [0.019, 0.019, -0.002], [0.06, 0.019, 0.002]])
    way = seam.tuck(points, np.tile([0.0, 0, 1], (4, 1)), np.full(4, 0.001), np.r_[skin, shell], np.r_[up, down])
    assert np.allclose(way, [0.003, 0.0005, 0, 0])


def test_a_large_triangle_stays_under_a_dent_between_its_corners(merita):
    seam = importlib.import_module(f"{merita.__name__}.moving_head.seam")
    x, y = np.meshgrid(np.arange(40) * 0.0005, np.arange(40) * 0.0005)
    skin = np.stack((x.ravel(), y.ravel(), -0.003 * np.exp(-((x.ravel() - 0.007) ** 2 + (y.ravel() - 0.007) ** 2) / 0.003**2)), 1)
    points = np.array([[0.001, 0.001, -0.001], [0.018, 0.001, -0.001], [0.001, 0.018, -0.001], [0.03, 0.03, -0.001]])
    up = lambda n: np.tile([0.0, 0, 1], (n, 1))
    way = seam.tuck_faces(points, up(4), np.full(4, 0.001), np.array([[0, 1, 2]]), skin, up(len(skin)))
    assert way[:3].min() > 0.0015 and way.max() < 0.0035 and way[3] == 0


def test_a_hole_beside_the_new_face_is_closed_again(merita):
    """the underside of an ear lobe looks like the inner shell of the head: a piece taken out all by itself is a hole, not part of the cut"""
    mend = importlib.import_module(merita.__name__ + ".moving_head.seam").mend
    i = np.arange(31 * 31).reshape(31, 31)
    faces = np.concatenate([np.stack(t, -1).reshape(-1, 3) for t in ((i[:-1, :-1], i[:-1, 1:], i[1:, 1:]), (i[:-1, :-1], i[1:, 1:], i[1:, :-1]))])
    x, y = (faces % 31).mean(1), (faces // 31).mean(1)
    face, hole, under = x < 12, (np.hypot(x - 20, y - 20) < 2), (np.hypot(x - 20, y - 8) < 2)
    tongue = (x < 16) & (np.abs(y - 25) < 2)  # goes on from the cut: belongs to it
    kept = mend(faces, ~(face | hole | under | tongue), under)
    assert (kept == ~(face | under | tongue)).all()
    assert mend(faces, np.ones(len(faces), bool), under).all()


def test_the_drop_of_the_jaw_runs_out_over_the_whole_neck(merita):
    seam = importlib.import_module(f"{merita.__name__}.moving_head.seam")
    x, y = np.meshgrid(np.arange(0, 21), np.arange(0, 41))
    points = np.stack((x.ravel(), -y.ravel(), 0 * x.ravel()), 1) * 0.002  # 4 x 8 cm, the chin at the top, the collar at the bottom
    at = np.arange(x.size).reshape(x.shape)
    faces = np.concatenate([np.stack([q.ravel() for q in t], 1) for t in ((at[:-1, :-1], at[1:, :-1], at[1:, 1:]), (at[:-1, :-1], at[1:, 1:], at[:-1, 1:]))])
    drop = np.clip(1 - y.ravel() / 8, 0, 1)  # 3 cm that end within 16 mm: the skin would pass over itself
    moves = np.stack((0 * drop, -0.03 * drop, 0 * drop), 1)[None]
    turned = lambda m: (np.diff((points + m[0])[:, 1].reshape(x.shape), axis=0) >= 0).any()
    fixed = (y.ravel() < 1) | (y.ravel() > 39)
    out = seam.ease(moves, faces, points, ~fixed)
    assert turned(moves) and not turned(out)
    assert np.array_equal(out[0][fixed], moves[0][fixed])
    assert np.abs(np.diff(out[0][:, 1].reshape(x.shape), axis=0)).max() < 0.0016


def test_both_sides_of_a_thin_sheet_go_together(merita):
    """behind the skin of the chest lies the inside of the collar: when the mouth opened, the skin sank through it and showed patches of cloth"""
    seam = importlib.import_module(f"{merita.__name__}.moving_head.seam")
    x, y = np.meshgrid(np.arange(0, 21), np.arange(0, 41))
    front = np.stack((x.ravel(), -y.ravel(), 0 * x.ravel()), 1) * 0.002
    at = np.arange(x.size).reshape(x.shape)
    faces = np.concatenate([np.stack([q.ravel() for q in t], 1) for t in ((at[:-1, :-1], at[1:, :-1], at[1:, 1:]), (at[:-1, :-1], at[1:, 1:], at[:-1, 1:]))])
    behind = faces[(y.ravel()[faces] > 20).all(1)][:, ::-1] + len(front)  # ends in the middle of the neck, joined to the front at the collar
    back = front - [0, 0, 0.002] * (y.ravel() < 40)[:, None]
    points, faces, rows = np.r_[front, back], np.r_[faces, behind], np.r_[y.ravel(), y.ravel()]
    drop = np.r_[np.clip(1 - y.ravel() / 8, 0, 1), 0 * y.ravel()]
    moves = np.stack((0 * drop, -0.03 * drop, -0.02 * drop), 1)[None]
    fixed = (rows < 1) | (rows > 39)
    out = seam.ease(moves, faces, points, ~fixed)[0]
    front, back = ((points + out)[k * len(front) :][: len(front)][(y.ravel() > 20) & (y.ravel() < 39)] for k in (0, 1))
    assert (front - back)[:, 2].min() > 0.001
    assert out[rows == 20][:, 1].min() < -0.005  # and still give way to the jaw
