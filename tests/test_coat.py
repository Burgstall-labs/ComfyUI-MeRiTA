"""Paint on the texture of the character: one coat per step, and only on the triangles that are meant."""
import importlib

import numpy as np
import pytest


@pytest.fixture
def coat(merita):
    return importlib.import_module(f"{merita.__name__}.moving_head.coat")


def two_squares(gap=0):
    """two squares of two triangles each, side by side in a texture of 40 x 20 texels, `gap` texels apart"""
    a = np.array([[2, 2], [18, 2], [18, 18], [2, 18]], float)
    b = a + [16 + gap, 0]
    f = np.array([[0, 1, 2], [0, 2, 3]])
    return np.concatenate([a[f], b[f]])


def test_a_tone_is_laid_once_where_two_parts_meet(coat):
    """the triangles are drawn a little larger than they are, so that no gap stays between them"""
    corners = two_squares()
    texture = np.full((22, 40, 3), 0.5, "f4")
    layer = coat.Coat(texture, coat.owners(corners, 40, 22), np.ones(4, bool))
    for part in (corners[:2], corners[2:]):
        for y, x, _, _ in layer.places(part):
            layer.lay(y, x, layer.before[y, x] * 0.8, np.ones((len(y), 1)))
    painted = texture[3:17, 3:33]
    assert np.allclose(painted, 0.4, atol=1e-6), "twice would be 0.32"


def test_the_thicker_paint_counts_where_triangles_overlap(coat):
    corners = two_squares()
    for order in ((0, 1), (1, 0)):
        texture = np.zeros((22, 40, 3), "f4")
        layer = coat.Coat(texture, coat.owners(corners, 40, 22), np.ones(4, bool))
        for k in order:
            for y, x, _, _ in layer.places(corners[2 * k : 2 * k + 2]):
                layer.lay(y, x, np.ones((len(y), 3)), np.full((len(y), 1), [1.0, 0.0][k]))
        assert np.allclose(texture[3:17, 3:17], 1) and np.allclose(texture[3:17, 21:33], 0)


def test_paint_does_not_run_onto_a_neighbour_in_the_texture(coat):
    """another part of the body can lie right beside it there"""
    corners = two_squares()
    texture = np.zeros((22, 40, 3), "f4")
    layer = coat.Coat(texture, coat.owners(corners, 40, 22), np.array([True, True, False, False]))
    for y, x, _, _ in layer.places(corners[:2]):
        layer.lay(y, x, np.ones((len(y), 3)), np.ones((len(y), 1)))
    assert np.allclose(texture[3:17, 3:17], 1) and np.allclose(texture[3:17, 19:], 0)
    assert texture[1, 5:15].max() > 0, "but the empty rim around it is painted: the renderer mixes it in"


def test_places_know_their_triangle_and_the_share_of_its_corners(coat):
    corners = two_squares()
    layer = coat.Coat(np.zeros((22, 40, 3), "f4"), coat.owners(corners, 40, 22), np.ones(4, bool))
    for y, x, face, share in layer.places(corners):
        assert np.allclose(share.sum(1), 1) and (share >= 0).all()
        at = (corners[face] * share[..., None]).sum(1) - 0.5
        inside = (x > 2) & (x < 33) & (y > 2) & (y < 17)
        assert np.abs(at - np.c_[x, y])[inside].max() < 1.0
