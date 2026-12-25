"""The locks of the photographed hair as heights on the smooth hair body."""

import importlib

import numpy as np
import pytest

PX = 4.0  # pixels per mm


@pytest.fixture
def relief(merita):
    return importlib.import_module(f"{merita.__name__}.moving_head.relief")


def head(wave, count=30, size=700, radius=70.0):
    """a round head of hair whose outline goes in and out by `wave` mm"""
    y, x = np.mgrid[:size, :size]
    dx, dy = (x - size / 2) / PX, (y - size / 2) / PX
    return np.hypot(dx, dy) < radius + wave * np.sin(count * np.arctan2(dy, dx))


def test_the_outline_tells_how_deep_the_locks_are(relief):
    smooth, waved, more = (relief.waves(head(w), head(w), PX) for w in (0.0, 1.5, 3.0))
    assert smooth < 0.5
    assert 2.0 < waved < 3.6 and 4.2 < more < 7.0  # from valley to top


def test_only_the_outline_of_the_hair_counts(relief):
    figure = head(3.0)
    hair = figure.copy()
    hair[350:] = False  # the lower half is a torn garment
    figure[:350] = head(0.0)[:350]
    assert relief.waves(figure, hair & figure, PX) < 1.0


def stripes(level=0.4, slope=0.0, width=12.0, size=512):
    y, x = np.mgrid[:size, :size]
    light = level * (1 + 0.5 * np.sin(2 * np.pi * x / PX / width)) * np.exp(slope * y / size)
    return np.repeat(light[..., None], 3, 2).astype("f4")


def test_light_locks_stand_out_and_the_gaps_between_them_lie_deep(relief):
    hair = np.ones((512, 512), bool)
    h = relief.heights(stripes(), hair, PX)
    crest, valley = int(3 * PX + 24 * PX), int(9 * PX + 24 * PX)
    assert h[256, crest] > 0.75 and h[256, valley] < 0.25
    assert np.abs(relief.heights(stripes(0.1), hair, PX) - h)[100:-100, 100:-100].max() < 0.25  # black hair as brown hair
    assert np.abs(relief.heights(stripes(slope=1.5), hair, PX) - h)[100:-100, 100:-100].max() < 0.1  # the light on the whole head is no lock


def test_what_is_beside_the_hair_does_not_shape_it(relief):
    hair = np.zeros((512, 512), bool)
    hair[:, :300] = True
    picture = stripes()
    other = picture.copy()
    other[:, 300:] = 1.0
    assert np.abs(relief.heights(picture, hair, PX) - relief.heights(other, hair, PX))[:, :299].max() < 1e-4


def test_hair_without_locks_stays_smooth(relief):
    flat = np.full((512, 512, 3), 0.3, "f4") + np.random.default_rng(0).normal(0, 0.002, (512, 512, 1)).astype("f4")
    h = relief.heights(flat, np.ones((512, 512), bool), PX)
    assert np.abs(h - 0.5).max() < 0.12


def test_the_relief_ends_at_the_edge_and_leaves_room_below(relief):
    height = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.5])
    edge = np.array([0.0, 0.004, 0.05, 0.05, 0.05, 0.0, 0.05])  # m to the edge of the hair
    room = np.array([0.02, 0.02, 0.02, 0.02, 0.001, 0.02, 0.02])  # m to what lies below
    m = relief.moves(height, edge, room, 0.006)
    assert m[0] == 0 and m[5] == 0
    assert 0 < m[1] < m[2] <= 0.006
    assert -0.003 <= m[3] < 0
    assert -0.0005 <= m[4] <= 0
    assert abs(m[6]) < 0.0012  # the volume of the hair stays


def ball(radius=0.1, count=40000):
    k = np.arange(count) + 0.5
    z = 1 - 2 * k / count
    a = np.pi * (1 + 5**0.5) * k
    n = np.stack((np.sqrt(1 - z * z) * np.cos(a), z, np.sqrt(1 - z * z) * np.sin(a)), 1)
    return n * radius, n


def seen(points):
    """front view, 2 pixels per mm: right, down"""
    return np.stack((points[:, 0], -points[:, 1]), 1) * 2000 + 300


def test_a_dent_in_the_hair_is_filled_to_the_outline_of_the_portrait(relief):
    points, normals = ball()
    dent = np.exp(-((np.arctan2(points[:, 1], points[:, 0]) - 0.8) ** 2) / 0.25**2) * 0.008  # a groove across the outline
    body = points - normals * dent[:, None]
    y, x = np.mgrid[:600, :600]
    outside = np.hypot(x - 300, y - 300) > 200
    m = relief.to_outline(body, normals, [(seen, normals[:, 2], outside, 2.0)])
    left = dent - m
    assert np.abs(left[np.abs(normals[:, 2]) < 0.1]).max() < 0.0025  # where the outline shows it
    assert np.abs(m[np.abs(normals[:, 2]) > 0.8]).max() < 0.001  # what the portrait does not show stays


def test_a_body_that_agrees_with_the_portrait_stays(relief):
    points, normals = ball()
    y, x = np.mgrid[:600, :600]
    m = relief.to_outline(points, normals, [(seen, normals[:, 2], np.hypot(x - 300, y - 300) > 200, 2.0)])
    assert np.abs(m).max() < 0.0006


def test_the_outline_moves_the_hair_only_so_far(relief):
    points, normals = ball()
    y, x = np.mgrid[:600, :600]
    m = relief.to_outline(points, normals, [(seen, normals[:, 2], np.hypot(x - 300, y - 300) > 280, 2.0)])
    assert m.max() <= relief.FURTHEST + 1e-9


def test_hair_moved_out_of_a_narrow_crease_is_not_torn(relief):
    n = 41
    x, y = np.meshgrid(np.arange(n) - n // 2, np.arange(n))
    before = np.stack((x, y, 0.0 * x), -1).reshape(-1, 3) * 0.001
    at = np.arange(n * n).reshape(n, n)
    edges = np.concatenate((np.stack((at[:, 1:].ravel(), at[:, :-1].ravel()), 1), np.stack((at[1:].ravel(), at[:-1].ravel()), 1)))
    count = np.bincount(edges.ravel(), minlength=n * n)

    def mean(v):
        out = np.zeros_like(v)
        np.add.at(out, edges[:, 0], v[edges[:, 1]])
        np.add.at(out, edges[:, 1], v[edges[:, 0]])
        return out / (count if v.ndim == 1 else count[:, None])

    side = np.sign(x).ravel() * (np.abs(x).ravel() < 4)  # in the crease the normals lean to either side
    way = np.stack((0.95 * side, 0 * side, np.sqrt(1 - (0.95 * side) ** 2)), 1)
    after = before + 0.008 * way
    length = lambda v: np.linalg.norm(v[edges[:, 0]] - v[edges[:, 1]], axis=1).max() * 1000
    out = relief.untorn(before, after, edges, mean)
    assert length(after) > 7 and length(out) < 2.6
    level = np.abs(x).ravel() > 14
    assert np.allclose(out[level], after[level])
