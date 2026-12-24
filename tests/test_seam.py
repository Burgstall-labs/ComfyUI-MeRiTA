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
