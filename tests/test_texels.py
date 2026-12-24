"""Which triangle a texel of the character's picture belongs to: painting must neither leave gaps nor touch a neighbour."""
import importlib

import numpy as np
import pytest


@pytest.fixture
def texels(merita):
    return importlib.import_module(f"{merita.__name__}.moving_head.texels")


def square(x, y, width, height):
    c = np.array([[x, y], [x + width, y], [x + width, y + height], [x, y + height]], float)
    return c[np.array([[0, 1, 2], [0, 2, 3]])]


def mixed_in(points):
    """texels (column, row) a renderer reads for these places"""
    low = np.floor(points - 0.5).astype(int)
    return {(x + i, y + j) for x, y in low for i in (0, 1) for j in (0, 1)}


def edge(corners, count=50):
    t = np.linspace(0, 1, count)[:, None]
    return np.concatenate([c[k] * (1 - t) + c[(k + 1) % 3] * t for c in corners for k in range(3)])


def test_every_texel_comes_once_also_where_parts_meet(texels):
    corners = np.concatenate([square(2, 2, 16, 16), square(18, 2, 16, 16)])
    y, x, face, share = [np.concatenate(k) for k in zip(*texels.Texels(corners, np.zeros(4, bool), 40, 22).places(np.ones(4, bool)))]
    assert len(set(zip(y, x))) == len(y)
    assert np.allclose(share.sum(1), 1) and (share >= -1e-6).all()
    at = (corners[face] * share[..., None]).sum(1) - 0.5
    assert np.abs(at - np.c_[x, y]).max() < 1.0


@pytest.mark.parametrize("corners", [square(3.3, 4.6, 20.4, 9.2), np.array([[[2.2, 3.1], [30.4, 5.2], [16.1, 4.6]]]), square(5.6, 4.6, 20, 0.3)])
def test_what_the_renderer_mixes_in_at_the_edge_is_painted(texels, corners):
    """also around long and thin triangles, which hold hardly any middle of a texel"""
    sheet = texels.Texels(corners, np.zeros(len(corners), bool), 40, 22)
    mine = {(b, a) for y, x, _, _ in sheet.places(np.ones(len(corners), bool)) for a, b in zip(y, x)}
    assert mixed_in(edge(corners)) <= mine


def test_paint_stays_off_a_neighbour_in_the_picture(texels):
    """a shoe can lie two texels from the hair there"""
    hair, shoe = square(2, 2, 14, 16), square(18, 2, 14, 16)
    sheet = texels.Texels(np.concatenate([hair, shoe]), np.zeros(4, bool), 40, 22)
    painted = {(b, a) for y, x, _, _ in sheet.places(np.array([True, True, False, False])) for a, b in zip(y, x)}
    assert mixed_in(edge(hair)) <= painted and not mixed_in(edge(shoe)) & painted


def test_triangles_without_room_own_nothing(texels):
    corners = np.concatenate([square(2, 2, 16, 16), np.full((1, 3, 2), 9.5)])
    sheet = texels.Texels(corners, np.array([False, False, True]), 40, 22)
    assert not list(sheet.places(np.array([False, False, True])))
