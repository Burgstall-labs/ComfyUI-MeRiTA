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
