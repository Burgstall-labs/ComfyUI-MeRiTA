"""Triangles without room in the texture. When a surface is unfolded, a few small triangles from all over it end up pressed to a line on
one and the same spot on the border of the picture, and show as light or dark glints. They take their colour from a neighbour instead."""

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .creases import weld
from .glb_edit import Writer, accessor
from .raster import raster
from .texels import Texels

ROOM = 1.0  # texels, a triangle with less, and with less than SHARE of what its size asks for, has no picture of its own
SHARE = 0.3
OFF = 0.1  # colour difference (0 ... 1) from which it can be seen
CELLS = (4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128)  # sides of the places for new patches, texels
MARGIN = 2  # texels left free around a patch
FEW = 3  # triangles in a patch so small that the generator may have given it any colour


def pressed_ones(uv, points, faces, size):
    """triangles that have no room in a picture of this size (height, width)"""
    h, w = size[:2]
    t = uv[faces] * [w, h]
    a, b = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
    p = points[faces]
    area = np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1) / 2
    room = np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) / 2
    return (room < ROOM) & (room < SHARE * area * room.sum() / max(area.sum(), 1e-20))


def own_points(count, faces, pressed):
    """-> faces in which pressed triangles share no point with the others, and the old number of every point; the first `count` stay"""
    used = np.zeros(count, bool)
    used[faces[~pressed]] = True
    shared = np.unique(faces[pressed][used[faces[pressed]]])
    number = np.arange(count)
    number[shared] = count + np.arange(len(shared))
    out = faces.copy()
    out[pressed] = number[faces[pressed]]
    return out, np.r_[np.arange(count), shared]


def separate(uv, points, faces, size):
    """Points of their own for the pressed triangles, so that they can be moved without the others"""
    return own_points(len(uv), faces, pressed_ones(uv, points, faces, size))


def separate_file(d, b, primitives, size):
    """The same in a GLB document: the new points carry everything the old ones had (skeleton, morph targets, normals) -> how many"""
    read = [[accessor(d, b, q["attributes"][k]) for k in ("TEXCOORD_0", "POSITION")] + [accessor(d, b, q["indices"]).reshape(-1, 3).astype(int)] for q in primitives]
    first = np.cumsum([0] + [len(uv) for uv, _, _ in read])
    uv, points = [np.concatenate([r[k] for r in read]).astype(float) for k in (0, 1)]
    pressed = pressed_ones(uv, points, np.concatenate([f + a for (_, _, f), a in zip(read, first)]), size)
    w, new = Writer(d, b), 0
    for q, (_, _, f), mine in zip(primitives, read, np.split(pressed, np.cumsum([len(f) for _, _, f in read])[:-1])):
        count = d["accessors"][q["attributes"]["POSITION"]]["count"]
        faces, source = own_points(count, f, mine)
        if len(source) == count:
            continue
        new += len(source) - count
        for table in [q["attributes"], *q.get("targets", [])]:
            for name, number in table.items():
                old = d["accessors"][number]
                table[name] = w.accessor(accessor(d, b, number)[source], old["type"], 34962, name == "POSITION")
                if old.get("normalized"):
                    d["accessors"][table[name]]["normalized"] = True
        q["indices"] = w.accessor(faces.astype("u4").ravel(), "SCALAR", 34963)
    return new


def room(uv, points, faces, texture, wanted):
    """Pressed triangles of `wanted` that have points of their own get a patch in an unused part of the picture, as large as their size asks
    for and in the colour around them. -> uv, texture, how many triangles. What finds no place is left as it is."""
    h, w = texture.shape[:2]
    pressed = pressed_ones(uv, points, faces, texture.shape)
    mine = _apart(len(uv), faces, pressed & wanted)
    if not mine.any():
        return uv, texture, 0
    # what the other triangles read is taken, with the neighbours a renderer mixes in
    used = raster(uv[faces[~pressed]] * [w, h] - 0.5, np.zeros((int((~pressed).sum()), 3)), w, h)[0] >= 0
    free = cv2.dilate(used.astype("u1"), np.ones((9, 9), "u1")) == 0
    # texels per length, and the colour at every place of the surface that is painted
    good = faces[~pressed]
    a, b, c = (points[good[:, k]] for k in range(3))
    t = uv[good] * [w, h]
    e, f = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2
    scale = np.sqrt(np.median((np.abs(e[:, 0] * f[:, 1] - e[:, 1] * f[:, 0]) / 2)[area > 0] / area[area > 0]))
    same = weld(points)
    total, count = np.zeros((len(points), 3)), np.zeros(len(points))
    x, y = ((0.8 * t + 0.2 * t.mean(1, keepdims=True)).reshape(-1, 2)).astype(int).T
    np.add.at(total, same[good.ravel()], texture[np.clip(y, 0, h - 1), np.clip(x, 0, w - 1)])
    np.add.at(count, same[good.ravel()], 1)
    pieces = []
    q = faces[mine]
    label = connected_components(coo_matrix((np.ones(2 * len(q)), (q[:, [0, 0]].ravel(), q[:, [1, 2]].ravel())), shape=(len(uv),) * 2))[1]
    for k in np.unique(label[q[:, 0]]):
        which = np.flatnonzero(mine)[label[q[:, 0]] == k]
        ids, local = np.unique(faces[which], return_inverse=True)
        local = local.reshape(-1, 3)
        flat = (points[ids] - points[ids].mean(0)) @ np.linalg.svd(points[ids] - points[ids].mean(0))[2][:2].T * scale
        flat -= flat.min(0)
        e, f = flat[local[:, 1]] - flat[local[:, 0]], flat[local[:, 2]] - flat[local[:, 0]]
        turn = e[:, 0] * f[:, 1] - e[:, 1] * f[:, 0]
        need = int(np.ceil(flat.max())) + 2 * MARGIN
        known = count[same[ids]] > 0
        if (turn.min() < 0 < turn.max()) or need > CELLS[-1] or not known.any():
            continue  # folded over itself, too large, or nothing to take the colour from
        colour = np.zeros((len(ids), 3))
        colour[known] = total[same[ids[known]]] / count[same[ids[known]], None]
        colour[~known] = colour[known].mean(0)
        _smooth(colour, local, known)
        pieces.append((need, which, ids, local, flat, colour))
    out, painted, done, places = uv.copy(), texture.copy(), 0, {}
    for need, which, ids, local, flat, colour in sorted(pieces, key=lambda p: -p[0]):
        for side in (s for s in CELLS if s >= need):
            if side not in places:
                ys, xs = h // side, w // side
                whole = free[: ys * side, : xs * side].reshape(ys, side, xs, side).all((1, 3))
                places[side] = [(j * side, i * side) for j, i in zip(*np.nonzero(whole))]
            while places[side] and not free[places[side][-1][0] :, places[side][-1][1] :][:side, :side].all():
                places[side].pop()
            if places[side]:
                break
        else:
            continue
        y0, x0 = places[side].pop()
        free[y0 : y0 + side, x0 : x0 + side] = False
        at = flat + (side - flat.max(0)) / 2
        cell = Texels(at[local], np.zeros(len(local), bool), side, side)
        on = cell.face >= 0
        patch = np.zeros((side * side, 3))
        patch[on] = (colour[local[cell.face[on]]] * cell.share[on, :, None]).sum(1)
        patch = patch.reshape(side, side, 3)
        near = distance_transform_edt(~on.reshape(side, side), return_distances=False, return_indices=True)
        painted[y0 : y0 + side, x0 : x0 + side] = patch[near[0], near[1]]
        out[ids] = (at + [x0, y0]) / [w, h]
        done += len(which)
    if not done:
        return uv, texture, 0
    return out, painted, done


def _apart(count, faces, chosen):
    """those of the chosen triangles that share no point with a triangle that is not"""
    while True:  # one that shares a point with one that stays has to stay too, or the one that stays is stretched across the picture
        own = np.ones(count, bool)
        own[faces[~chosen]] = False
        left = chosen & own[faces].all(1)
        if (left == chosen).all():
            return left
        chosen = left


def _smooth(colour, faces, known):
    """gives the points without a known colour that of their neighbours, in place"""
    i, j = faces[:, [0, 1, 2, 1, 2, 0]].ravel(), faces[:, [1, 2, 0, 0, 1, 2]].ravel()
    near = coo_matrix((np.ones(len(i)), (i, j)), shape=(len(colour),) * 2).tocsr()
    ways = np.asarray(near.sum(1))
    for _ in range(100):
        colour[~known] = (near @ colour / np.maximum(ways, 1))[~known]


def tiny_ones(count, faces):
    """triangles in patches of the texture that hold only a few of them"""
    piece = connected_components(coo_matrix((np.ones(2 * len(faces)), (faces[:, [0, 0]].ravel(), faces[:, [1, 2]].ravel())), shape=(count,) * 2))[1][faces[:, 0]]
    return np.bincount(piece)[piece] <= FEW


def move(uv, points, faces, texture):
    """-> uv with the pressed triangles that show moved onto the picture of a neighbour, how many. uv: v runs down the picture (height, width, 3; 0 ... 1)
    So are tiny patches of another colour in the middle of a surface that has only one"""
    h, w = texture.shape[:2]
    pressed = pressed_ones(uv, points, faces, texture.shape)
    tiny = tiny_ones(len(uv), faces) & ~pressed
    tiny = _apart(len(uv), faces, tiny)
    pressed = _apart(len(uv), faces, pressed) | tiny
    if not pressed.any():
        return uv, 0
    m = (uv[faces] * [w, h]).mean(1).astype(int)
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
        off = np.abs(colour[mine] - usual).max(1)
        if (off <= OFF).all():
            continue
        if tiny[mine].all() and ((off <= 1.5 * OFF).all() or np.percentile(np.abs(colour[beside] - usual).max(1), 80) > OFF):
            continue
        best = beside[np.abs(colour[beside] - usual).sum(1).argmin()]
        out[np.unique(faces[mine])] = uv[faces[best]].mean(0)
        count += len(mine)
    return out, count
