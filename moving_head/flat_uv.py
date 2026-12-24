"""Triangles without room in the texture. When a surface is unfolded, a few small triangles from all over it end up pressed to a line on
one and the same spot on the border of the picture, and show as light or dark glints. They take their colour from a neighbour instead."""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .creases import weld

ROOM = 1.0  # texels, a triangle with less, and with less than SHARE of what its size asks for, has no picture of its own
SHARE = 0.3
OFF = 0.1  # colour difference (0 ... 1) from which it can be seen


def move(uv, points, faces, texture):
    """-> uv with the pressed triangles that show moved onto the picture of a neighbour, how many. uv: v runs down the picture (height, width, 3; 0 ... 1)"""
    h, w = texture.shape[:2]
    t = uv[faces] * [w, h]
    a, b = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
    p = points[faces]
    size = np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1) / 2
    room = np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) / 2
    pressed = (room < ROOM) & (room < SHARE * size * room.sum() / max(size.sum(), 1e-20))
    while True:  # a triangle that shares a point with one that stays has to stay too, or the one that stays is stretched across the picture
        own = np.ones(len(uv), bool)
        own[faces[~pressed]] = False
        free = pressed & own[faces].all(1)
        if (free == pressed).all():
            break
        pressed = free
    if not pressed.any():
        return uv, 0
    m = t.mean(1).astype(int)
    colour = texture[np.clip(m[:, 1], 0, h - 1), np.clip(m[:, 0], 0, w - 1)]
    f = weld(points)[faces]
    q = faces[pressed]
    piece = connected_components(coo_matrix((np.ones(2 * len(q)), (q[:, [0, 0]].ravel(), q[:, [1, 2]].ravel())), shape=(len(uv),) * 2))[1]
    corner = np.zeros(len(points), bool)
    corner[f[pressed]] = True
    near = np.flatnonzero(~pressed & corner[f].any(1))
    out, count = uv.copy(), 0
    for k in np.unique(piece[q[:, 0]]):
        mine = np.flatnonzero(pressed)[piece[q[:, 0]] == k]
        beside = near[np.isin(f[near], f[mine]).any(1)]
        if not len(beside):
            continue
        usual = np.median(colour[beside], 0)
        if (np.abs(colour[mine] - usual).max(1) <= OFF).all():
            continue
        best = beside[np.abs(colour[beside] - usual).sum(1).argmin()]
        out[np.unique(faces[mine])] = uv[faces[best]].mean(0)
        count += len(mine)
    return out, count
