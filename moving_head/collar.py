"""Puts the border between skin and garment where the surface has it: the generated paint runs over the edge of the collar."""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import breadth_first_order, connected_components, dijkstra, maximum_flow
from scipy.spatial import cKDTree

REACH = 0.018  # m from the painted border: closer than this the paint is not trusted
CREASE = 0.004  # m, over this distance a crease is looked for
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
    """Which triangles are garment: between the sure ones on both sides the border runs where a cut costs least. A cut is cheap in a crease and
    a little cheaper along the paint than elsewhere, so the border is one short line all around and does not jump from one to the other.
    faces: of welded points; cloth: what the paint says, per triangle"""
    a, b, c = (points[faces[:, k]] for k in range(3))
    n = np.cross(b - a, c - a)
    middle = (a + b + c) / 3
    e = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), 1)
    key = e[:, 0].astype("i8") * (len(points) + 1) + e[:, 1]
    order = np.argsort(key, kind="stable")
    pair = np.flatnonzero(key[order][1:] == key[order][:-1])
    i, j = order[pair] % len(faces), order[pair + 1] % len(faces)
    way = middle[j] - middle[i]
    length = np.maximum(np.linalg.norm(way, axis=1), 1e-9)
    border = cloth[i] != cloth[j]
    out = cloth.copy()
    if not border.any():
        return out
    size = len(faces)
    graph = coo_matrix((np.r_[length, length], (np.r_[i, j], np.r_[j, i])), shape=(size, size)).tocsr()
    unsure = np.isfinite(dijkstra(graph, indices=np.unique(np.r_[i[border], j[border]]), min_only=True, limit=reach))
    if not (~unsure & cloth).any() or not (~unsure & ~cloth).any():
        return out
    # how hollow the surface is across an edge: the directions of the surface over CREASE on both sides, so that a rounded crease counts too
    near = np.flatnonzero(unsure)
    tree = cKDTree(middle)
    unit = lambda x: x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-15)
    k = np.flatnonzero(unsure[i] | unsure[j])
    i, j, border, side = i[k], j[k], border[k], points[e[order[pair[k]]]]
    across = unit(way[k])
    at = side.mean(1)
    hollow = np.zeros(len(k))
    d, q = tree.query(at, k=60, distance_upper_bound=CREASE, workers=8)
    own = unit(n[i] + n[j])
    there = np.isfinite(d)
    q = np.where(there, q, 0)
    t = np.einsum("nka,na->nk", middle[q] - at[:, None], across)
    same = there & (np.einsum("nka,na->nk", n[q], own) > 0)  # not the inner wall of the collar
    before = unit((n[q] * (same & (t < 0))[..., None]).sum(1))
    after = unit((n[q] * (same & (t > 0))[..., None]).sum(1))
    hollow = np.maximum(np.einsum("na,na->n", before - after, across), 0)
    cost = np.linalg.norm(side[:, 0] - side[:, 1], axis=1) / (1 + (hollow / 0.25) ** 2) * np.where(border, 0.6, 1.0)
    # one node for every unsure triangle, one for the sure garment and one for the sure skin
    node = np.where(cloth, len(near), len(near) + 1)
    node[near] = np.arange(len(near))
    u, v, w = node[i], node[j], np.maximum(np.round(cost * 1e6), 1).astype("i8")
    other = u != v
    net = coo_matrix((np.r_[w[other], w[other]], (np.r_[u[other], v[other]], np.r_[v[other], u[other]])), shape=(len(near) + 2,) * 2).tocsr()
    net.data = np.minimum(net.data, 2**30)
    net = net.astype("int32")
    flow = maximum_flow(net, len(near), len(near) + 1).flow
    left = (net - flow).tocsr()
    left.data[left.data < 0] = 0
    left.eliminate_zeros()
    garment = np.zeros(len(near) + 2, bool)
    garment[breadth_first_order(left, len(near), directed=True, return_predecessors=False)] = True
    piece = connected_components(net, directed=False)[1]
    held = np.isin(piece[:-2], piece[-2:])  # a loose crumb keeps its paint
    out[near[held]] = garment[:-2][held]
    return out


def clean(points, faces, colour, cloth, new, band=0.004):
    """The triangles in a narrow band along the border, two values per point (above 0: garment, below: skin, which makes a smooth line of the border,
    and the way to it) and paint(places, values) -> the colour a little further in on the same side and how much of it. colour, cloth, new: per triangle.
    The way goes along the surface: under the garment the skin goes on, and its border must not show on the outside"""
    middle = points[faces].mean(1)
    nothing = np.zeros(len(faces), bool), np.zeros((len(points), 2)), None
    corner = lambda k: np.unique(faces[k])
    if not new.any() or new.all():
        return nothing
    touched = np.unique(np.r_[corner(cloth != new), np.intersect1d(corner(new), corner(~new)), np.intersect1d(corner(cloth), corner(~cloth))])
    if not len(touched):
        return nothing
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    length = np.maximum(np.linalg.norm(points[e[:, 0]] - points[e[:, 1]], axis=1), 1e-9)
    graph = coo_matrix((length, (e[:, 0], e[:, 1])), shape=(len(points),) * 2).tocsr()  # an edge that is there twice must not count double
    graph.data[:] = np.linalg.norm(points[np.repeat(np.arange(len(points)), np.diff(graph.indptr))] - points[graph.indices], axis=1).clip(1e-9)
    way = np.minimum(dijkstra(graph, directed=False, indices=touched, min_only=True, limit=4 * band), 4 * band)
    far = way[faces].mean(1)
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

    def paint(x, values):
        value, far = values.T
        c = []
        for tree, shade in near:
            d, j = tree.query(x, k=24, workers=8)
            w = 1 / (d + 0.002) ** 2
            c.append((shade[j] * w[..., None]).sum(1) / w.sum(1)[:, None])
        s = sm(0.5 + 1.5 * value)[:, None]
        return c[0] * (1 - s) + c[1] * s, 1 - sm((far - band) / band)

    return here, np.c_[value, way], paint
