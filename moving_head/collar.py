"""Puts the border between skin and garment where the surface has it: the generated paint runs over the edge of the collar."""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

REACH = 0.018  # m from the painted border: closer than this the paint is not trusted
sm = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))
look = lambda c: np.c_[c.sum(1) / 3, c[:, 0] - c[:, 1], c[:, 1] - c[:, 2]] * [0.6, 1.6, 1.6]


def tell_apart(garment, skin, most=4000):
    """Colours of both -> function that says for colours whether they are garment, or None if the two look alike"""
    rng = np.random.default_rng(0)
    pick = lambda c: look(c[rng.permutation(len(c))[:most]])
    a, b = pick(garment), pick(skin)
    far = lambda s, x: cKDTree(s).query(x, k=8, workers=8)[0].mean(1)
    right = [far(a[::2], a[1::2]) < far(b[::2], a[1::2]), far(b[::2], b[1::2]) < far(a[::2], b[1::2])]
    if min(len(a), len(b)) < 40 or min(x.mean() for x in right) < 0.95:
        return None
    return lambda c: far(a, look(c)) < far(b, look(c))


def sides(points, faces, cloth, reach=REACH):
    """Which triangles are garment: from the sure ones on both sides the way goes on until they meet, and it is longer through a crease.
    faces: of welded points; cloth: what the paint says, per triangle"""
    a, b, c = (points[faces[:, k]] for k in range(3))
    n = np.cross(b - a, c - a)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-15)
    middle = (a + b + c) / 3
    e = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), 1)
    key = e[:, 0].astype("i8") * (len(points) + 1) + e[:, 1]
    order = np.argsort(key, kind="stable")
    pair = np.flatnonzero(key[order][1:] == key[order][:-1])
    i, j = order[pair] % len(faces), order[pair + 1] % len(faces)
    way = middle[j] - middle[i]
    length = np.maximum(np.linalg.norm(way, axis=1), 1e-9)
    turn = np.arccos(np.clip((n[i] * n[j]).sum(1), -1, 1)) * ((way * n[i]).sum(1) > 0)  # hollow edges only
    border = cloth[i] != cloth[j]
    out = cloth.copy()
    if not border.any():
        return out
    graph = lambda w: coo_matrix((np.r_[w, w], (np.r_[i, j], np.r_[j, i])), shape=(len(faces),) * 2).tocsr()
    sure = ~np.isfinite(dijkstra(graph(length), indices=np.unique(np.r_[i[border], j[border]]), min_only=True, limit=reach))
    if not (sure & cloth).any() or not (sure & ~cloth).any():
        return out
    cost = length + 0.08 * np.maximum(turn - 0.03 * length * 1e3, 0) + border * 0.0015
    start = dijkstra(graph(cost), indices=np.flatnonzero(sure), min_only=True, return_predecessors=True)[2]
    met = start >= 0
    out[met] = cloth[start[met]]
    return out


def clean(points, faces, colour, cloth, new, band=0.004):
    """The triangles in a narrow band along the border, a value per point (above 0: garment, below: skin) that makes a smooth line of the border, and
    paint(places, values) -> the colour a little further in on the same side and how much of it. colour, cloth, new: per triangle"""
    middle = points[faces].mean(1)
    nothing = np.zeros(len(faces), bool), np.zeros(len(points)), None
    corner = lambda k: np.unique(faces[k])
    if not new.any() or new.all():
        return nothing
    touched = np.unique(np.r_[corner(cloth != new), np.intersect1d(corner(new), corner(~new)), np.intersect1d(corner(cloth), corner(~cloth))])
    edge = cKDTree(points[touched])
    far = edge.query(middle, workers=8)[0]
    near = []
    for side in (~new, new):
        good = side & (cloth == new) & (far > band)
        if good.sum() < 30:
            return nothing
        near.append((cKDTree(middle[good]), colour[good]))
    # a shadow under the chin can look like the garment too: only near the garment
    here = (far < 2 * band + 0.004) & (cKDTree(points[corner(new)]).query(middle, workers=8)[0] < 0.03)
    at = lambda w: np.bincount(faces.ravel(), weights=np.repeat(w, 3), minlength=len(points))
    count = np.maximum(at(np.ones(len(faces))), 1)
    value = at(new * 2.0 - 1) / count
    for _ in range(2):
        value = at(value[faces].mean(1)) / count

    def paint(x, value):
        c = []
        for tree, shade in near:
            d, j = tree.query(x, k=24, workers=8)
            w = 1 / (d + 0.002) ** 2
            c.append((shade[j] * w[..., None]).sum(1) / w.sum(1)[:, None])
        s = sm(0.5 + 1.5 * value)[:, None]
        return c[0] * (1 - s) + c[1] * s, 1 - sm((edge.query(x, workers=8)[0] - band) / band)

    return here, value, paint
