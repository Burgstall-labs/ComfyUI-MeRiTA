"""Smooths out the crumpled spots of the generated surface: small triangles that lie the wrong way round show as black slivers.

Beside the new face the generated skin may also be lumpy, with no triangle the wrong way round: even_out."""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree

COHERENT = 0.6  # how much the triangles around one must agree on a direction before it can be called wrong
ROUNDS = 40
LEAN = np.cos(np.radians(30))  # next to the new face a triangle that leans this much is a dent

REACH = 0.006  # metres: lumps narrower than about twice this are evened out
LUMP = 0.00015  # skin that stays closer than this to its even shape is left alone
MOST = 0.004
COVER = 0.004  # metres: skin that ends this close to the new face ends under it


def weld(points):
    """Index of the first point at the same place: along the seams of the texture every point is there more than once"""
    first, same = np.unique((points * 2e5).round().astype("i8"), axis=0, return_index=True, return_inverse=True)[1:]
    return first[same.ravel()]


def flipped(points, faces, soft=None):
    """Triangles that face against the ones around them, where those agree with each other; between points of soft it is enough that they lean. faces: of welded points"""
    a, b, c = (points[faces[:, k]] for k in range(3))
    n = np.cross(b - a, c - a)
    size = np.linalg.norm(n, axis=1)
    at = lambda w: np.bincount(faces.ravel(), weights=np.repeat(w, 3), minlength=len(points))
    around = np.stack([at(n[:, k])[faces].sum(1) for k in range(3)], 1) - 3 * n
    total = at(size)[faces].sum(1) - 3 * size
    length = np.linalg.norm(around, axis=1)
    limit = 0 if soft is None else LEAN * soft[faces].all(1)
    return (length > COHERENT * total) & ((n * around).sum(1) < limit * size * length)


def _links(points, faces):
    """-> index of the first point at the same place, triangles of those points, which points are neighbours, how many each has"""
    same = weld(points)
    f = same[faces]
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])]
    e = np.concatenate([f[:, [k, (k + 1) % 3]] for k in range(3)])
    links = coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(len(points),) * 2).tocsr()
    links.data[:] = 1
    return same, f, links, np.maximum(np.asarray(links.sum(1)).ravel(), 1)


def open_edge(faces, count):
    """Which points lie where the surface ends. faces: of welded points"""
    e = np.sort(np.concatenate([faces[:, [k, (k + 1) % 3]] for k in range(3)]), axis=1)
    pairs, times = np.unique(e, axis=0, return_counts=True)
    out = np.zeros(count, bool)
    out[pairs[times == 1]] = True
    return out


def under(points, corners, faces):
    """Which points lie at the surface of another mesh"""
    t = corners[faces]
    return cKDTree(np.concatenate([corners, t.mean(1), *((t[:, k] + t[:, k - 1]) / 2 for k in range(3))])).query(points, workers=8)[0] < COVER


def even_out(points, faces, where, covered=None):
    """-> points with the lumps and pits of skin that should be smooth evened out, which points moved. Only points of `where` move, and even skin stays as it is.
    So does the open edge where something else covers it: it has neighbours on one side only, which would draw it back from there"""
    same, f, links, count = _links(points, faces)
    free = (np.bincount(same, weights=where, minlength=len(points)) > 0) & (np.bincount(f.ravel(), minlength=len(points)) > 0)
    if covered is not None:
        free &= ~(open_edge(f, len(points)) & covered)
    k = np.flatnonzero(free)
    if not len(k):
        return points.copy(), np.zeros(len(points), bool)
    near = links[k]
    edge = np.median(np.linalg.norm(points[np.repeat(k, np.diff(near.indptr))] - points[near.indices], axis=1))
    rounds = int(np.clip(2 * (REACH / edge) ** 2, 10, 400))

    def spread(x, times):
        x = x.copy()
        for _ in range(times):
            x[k] = (x[k] + (near @ x) / count[k].reshape((-1,) + (1,) * (x.ndim - 1))) / 2
        return x

    even = spread(points, rounds)
    even += spread(points - even, rounds)  # gives the roundness of the cheek back
    move = even - points
    # how lumpy the skin is around each point: what leaves the surface counts, not what slides along it
    height = np.zeros(len(points))
    height[k] = np.abs((move * normals(even, f, np.zeros_like(points)))[k].sum(1))
    height = spread(height, max(rounds // 4, 3))
    much = np.clip(height / LUMP - 1, 0, 1)
    much = much * much * (3 - 2 * much)
    move *= (much * np.minimum(1, MOST / np.maximum(np.linalg.norm(move, axis=1), 1e-12)))[:, None]
    if not much.any():
        return points.copy(), much > 0
    # thin triangles turn over where one corner goes further than the others: there the corners go the way of their neighbours
    before = flipped(points, f)
    for _ in range(ROUNDS):
        turned = np.unique(f[flipped(points + move, f) & ~before])
        turned = turned[free[turned]]
        if not len(turned):
            break
        move[turned] = (move[turned] + (links[turned] @ move) / count[turned, None]) / 2
    return (points + move)[same], (np.abs(move).max(1) > 0)[same]


def smooth_out(points, faces, soft=None):
    """-> points with the crumpled spots spread out between their neighbours, which points moved"""
    same, f, links, count = _links(points, faces)
    if soft is not None:
        soft = np.bincount(same, weights=soft, minlength=len(points)) > 0
    out = points.copy()
    moved = np.zeros(len(points), bool)
    for _ in range(ROUNDS):
        wrong = flipped(out, f, soft)
        if not wrong.any():
            break
        k = np.unique(f[wrong])
        out[k] = (links[k] @ out) / count[k, None]
        moved[k] = True
    return out[same], moved[same]


def normals(points, faces, old=None):
    """Smooth normals, the same on both sides of a texture seam; old: taken where the triangles cancel each other out"""
    f = weld(points)[faces]
    a, b, c = (points[f[:, k]] for k in range(3))
    n = np.cross(b - a, c - a)
    same = weld(points)
    out = np.stack([np.bincount(f.ravel(), weights=np.repeat(n[:, k], 3), minlength=len(points)) for k in range(3)], 1)[same]
    length = np.linalg.norm(out, axis=1, keepdims=True)
    if old is None:
        return out / np.maximum(length, 1e-12)
    return np.where(length > 1e-12, out / np.maximum(length, 1e-12), old)


def lining(points, faces, old, depth):
    """The back of a thin shell: its triangles turned round, `depth` behind it -> corners, their normals and the points they come from (3 per triangle)"""
    a, b, c = (points[faces[:, k]] for k in range(3))
    faces = faces[np.linalg.norm(np.cross(b - a, c - a), axis=1) > 1e-13]
    r = faces[:, ::-1].ravel()
    n = normals(points, faces, old)[r]
    return points[r] - depth * n, -n, r
