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


def test_what_the_cut_leaves_loose_goes_but_not_what_was_loose_before(merita):
    hairline = importlib.import_module(f"{merita.__name__}.moving_head.hairline")
    x, y = np.meshgrid(np.arange(21) * 0.005, np.arange(21) * 0.005)
    points = np.stack((x.ravel(), y.ravel(), 0 * x.ravel()), 1)
    i = (np.arange(20)[:, None] * 21 + np.arange(20)).ravel()
    faces = np.r_[np.c_[i, i + 1, i + 22], np.c_[i, i + 22, i + 21]]
    middle = points[faces].mean(1)
    button = np.array([[0.2, 0, 0], [0.21, 0, 0], [0.2, 0.01, 0]])
    # the right half has points of its own along the shared edge, as two parts of one model have
    right = middle[:, 0] > 0.05
    points = np.r_[points, points, button]
    faces = np.r_[faces + np.where(right, 21 * 21, 0)[:, None], [[882, 883, 884]]]
    kept = np.ones(len(faces), bool)
    d = np.abs(middle[:, :2] - [0.05, 0.05]).max(1)
    kept[:-1] = (d < 0.009) | (d > 0.021)
    loose = hairline.loose(points, faces, kept)
    assert (loose[:-1] == (d < 0.009)).all() and loose.any()
    assert not loose[-1]


def test_skin_beside_the_hair_goes_just_under_it(merita):
    hairline = importlib.import_module(f"{merita.__name__}.moving_head.hairline")
    up = np.array([0.4, -0.3, -2.0, 9.0, 0.4, 0.4]) * 1e-3
    distance = np.array([1.0, 2.0, 2.0, 9.5, 8.0, 1.0]) * 1e-3
    share = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 0.2])
    # through the hair, just under it, deep under it, far above, far beside, beside the rim that is under the skin itself
    assert np.allclose(hairline.press_beside(up, distance, share) * 1e3, [1.2, 0.5, 0, 0, 0, 0])


def test_only_small_spots_of_hair_that_come_through_the_face_are_chips(merita):
    hairline = importlib.import_module(f"{merita.__name__}.moving_head.hairline")
    x, y = np.meshgrid(np.arange(41) * 0.001, np.arange(41) * 0.001)
    points = np.stack((x.ravel(), y.ravel(), 0 * x.ravel()), 1)
    i = (np.arange(40)[:, None] * 41 + np.arange(40)).ravel()
    quads = np.c_[i, i + 1, i + 42, i + 41]
    height = np.where(points[:, 0] < 0.03, -0.001, np.inf)  # the right side lies beside the face
    spot = np.linalg.norm(points[:, :2] - [0.01, 0.01], axis=1) < 0.0021
    lock = (points[:, 0] > 0.02) & (points[:, 1] > 0.03)
    height[spot | (lock & np.isfinite(height))] = 0.0004
    assert (hairline.chips(points, quads, height) == spot).all()
