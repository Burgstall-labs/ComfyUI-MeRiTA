"""Skin that no portrait shows, under the chin, must not be a block of another colour."""

import importlib

import numpy as np


def under_the_chin(merita, gap=0.024, light=(0.80, 0.70, 0.40)):
    """points of a strip of skin 1 mm apart: photographed on both sides, generated and yellowish in between"""
    extend = importlib.import_module(f"{merita.__name__}.moving_head.photo_extend")
    x, z = np.meshgrid(np.arange(0, 0.1, 0.0007), np.arange(0, 0.04, 0.0007))
    points = np.stack((x.ravel(), 0 * x.ravel(), z.ravel()), 1)
    asked = np.abs(points[:, 0] - 0.05) < gap / 2
    grain = np.random.default_rng(0).normal(0, 0.02, (len(points), 1))
    colour = np.where(asked[:, None], light, (0.62, 0.48, 0.38)) + grain
    return extend, points, colour, asked, grain


def test_skin_between_photographed_skin_takes_its_colour_and_keeps_its_grain(merita):
    extend, points, colour, asked, grain = under_the_chin(merita)
    new = extend.carry(points, colour, (~asked).astype(float), asked.astype(float))
    assert np.abs(new[asked].mean(0) - (0.62, 0.48, 0.38)).max() < 0.02
    assert (new[asked] - new[asked].mean(0)).std() > 0.7 * grain.std()
    assert np.array_equal(new[~asked], colour[~asked])


def test_skin_far_from_every_photographed_point_stays(merita):
    extend, points, colour, asked, _ = under_the_chin(merita)
    far = points[:, 0] > 0.099
    known = (points[:, 0] < 0.02).astype(float)
    new = extend.carry(points, colour, known, 1 - known)
    assert np.allclose(new[far], colour[far], atol=1e-3)


def test_two_surfaces_that_meet_take_the_same_colour(merita):
    extend, points, colour, asked, _ = under_the_chin(merita)
    face, body = points[:, 0] < 0.05, points[:, 0] >= 0.05
    seen = lambda x: (points[x & ~asked], colour[x & ~asked])
    a = extend.carry(points[face], colour[face], (~asked[face]).astype(float), asked[face].astype(float), seen(body))
    b = extend.carry(points[body], colour[body], (~asked[body]).astype(float), asked[body].astype(float), seen(face))
    left, right = points[face][:, 0] > 0.047, points[body][:, 0] < 0.053
    assert np.abs(a[left].mean(0) - b[right].mean(0)).max() < 0.01


def test_skin_under_the_chin_that_a_yellow_shirt_has_coloured_is_skin_and_hair_is_not(merita):
    extend = importlib.import_module(f"{merita.__name__}.moving_head.photo_extend")
    skin = np.array((0.81, 0.64, 0.52))
    off = lambda c: np.linalg.norm(extend.chroma(np.array([c])) - extend.chroma(skin), axis=1) + 0.1 * abs(np.log(sum(c) / skin.sum()))
    share = lambda c, border, below: extend.under_chin(off(c), np.array([border]), np.array([below]))[0]
    yellow, hair = (0.75, 0.58, 0.29), (0.30, 0.17, 0.10)
    assert share(yellow, 0.002, 0.0) > 0.95
    assert share(hair, 0.002, 0.0) < 0.05
    assert share(yellow, 0.040, 0.03) == 0  # further down it may be the shirt itself
    assert share(yellow, 0.002, -0.05) == 0  # beside the face


def test_a_dark_blot_in_the_generated_skin_goes_and_the_grain_stays(merita):
    extend, points, colour, asked, grain = under_the_chin(merita)
    blot = asked & (np.hypot((points[:, 0] - 0.05) / 0.004, (points[:, 2] - 0.02) / 0.002) < 1)
    colour[blot] -= 0.25
    new = extend.carry(points, colour, (~asked).astype(float), asked.astype(float))
    around = asked & ~blot
    assert np.abs(new[blot].mean(0) - new[around].mean(0)).max() < 0.07
    assert (new[around] - new[around].mean(0)).std() > 0.7 * grain.std()


def test_a_strand_of_dark_hair_before_the_neck_is_not_painted_on_the_skin(merita):
    photo_extend = importlib.import_module(f"{merita.__name__}.moving_head.photo_extend")
    skin = np.array([0.76, 0.58, 0.47])
    gen = np.tile(skin, (4, 1))
    pho = np.stack((skin * 0.95, skin * 0.85, skin * 0.55, np.array([0.12, 0.10, 0.10])))  # skin, its soft shadow, hair mixed with skin, hair
    s = photo_extend.strand(gen, pho, np.ones(4))
    assert s[0] == 0 and s[1] < 0.05 and s[2] > 0.95 and s[3] == 1
    assert (photo_extend.strand(gen, pho, np.zeros(4)) == 0).all()  # on hair the photo may be as dark as it likes


def test_what_stands_off_the_head_above_the_eyes_is_no_skin(merita):
    extend = importlib.import_module(f"{merita.__name__}.moving_head.photo_extend")
    y, x = np.mgrid[-0.05:0.05:0.002, -0.04:0.04:0.002]
    head = np.c_[x.ravel(), y.ravel(), np.zeros(x.size)]
    normals = np.tile([0.0, 0.0, 1.0], (len(head), 1))
    up = np.array([0, 0, 1.0])
    peak = extend.stands_off(head + 0.015 * up, head, normals, 0.0)
    assert peak[head[:, 1] > 0.012].min() > 0.99  # the peak of a cap
    assert peak[head[:, 1] < -0.001].max() < 0.01  # a loose surface at the jaw or the neck
    assert extend.stands_off(head + 0.004 * up, head, normals, 0.0).max() < 0.01  # skin that does not fit exactly
