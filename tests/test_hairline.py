"""The rim of the photographed hair."""
import importlib

import numpy as np


def part(merita, name):
    return importlib.import_module(f"{merita.__name__}.moving_head.{name}")


def sheet(nx, ny, step=0.0015):
    x, y = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    i = (x * ny + y)[:-1, :-1].ravel()
    return np.stack((x.ravel() * step, y.ravel() * step, 0 * x.ravel()), 1), np.stack((i, i + ny, i + ny + 1, i + 1), 1)


def test_a_small_piece_behind_the_thin_rim_is_a_crumb(merita):
    hairline = part(merita, "hairline")
    points, quads = sheet(80, 40)
    share = np.ones(len(points))
    share[(points[:, 0] > 0.0975) & (points[:, 0] < 0.1035)] = 0.4  # the rim between the hair and a piece of 1.5 x 6 cm
    big = hairline.crumbs(points, quads, share)
    assert (big == -1).all()  # a lock of 9 cm2 is no crumb
    share[(points[:, 0] > 0.10) & (points[:, 1] > 0.02)] = 0.1
    piece = hairline.crumbs(points, quads, share)
    crumb = piece >= 0
    assert crumb.sum() > 50 and points[crumb][:, 0].min() > 0.10 and points[crumb][:, 1].max() < 0.021 and len(np.unique(piece)) == 2
    near = hairline.around(points, points[crumb], points[(share > 0.7) & ~crumb])
    assert near[crumb].all() and not near[(share > 0.7) & ~crumb].any()


def test_only_hair_that_lies_on_the_skin_takes_its_colour(merita):
    shown = part(merita, "hairline").skin_shines_through(np.array([-0.002, 0.0005, 0.002, 0.006]))
    assert shown[0] == shown[1] == 1 and 0.4 < shown[2] < 0.6 and shown[3] == 0


def test_the_skin_next_to_the_hair_shows_the_photograph(merita):
    share = part(merita, "hairline").photo_share(np.array([0.0, 1.9, 3.25, 5.0]))
    assert share[0] == share[1] == 1 and 0.4 < share[2] < 0.6 and share[3] == 0


def test_only_what_has_the_new_face_behind_it_stands_before_it(merita):
    face, _ = sheet(20, 20, 0.003)
    points = np.array([[0.03, 0.03, 0.004], [0.03, 0.03, -0.004], [0.03, 0.03, 0.03], [0.065, 0.03, 0.004], [0.03, 0.03, 0.001]])
    assert part(merita, "hairline").before_face(points, face, np.tile([0.0, 0, 1], (len(face), 1))).tolist() == [True, False, False, False, False]
