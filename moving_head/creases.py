"""Smooths out the crumpled spots of the generated surface: small triangles that lie the wrong way round show as black slivers."""

import numpy as np
from scipy.sparse import coo_matrix

COHERENT = 0.6  # how much the triangles around one must agree on a direction before it can be called wrong
ROUNDS = 40
LEAN = np.cos(np.radians(30))  # next to the new face a triangle that leans this much is a dent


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


def smooth_out(points, faces, soft=None):
    """-> points with the crumpled spots spread out between their neighbours, which points moved"""
    same = weld(points)
    f = same[faces]
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])]
    e = np.concatenate([f[:, [k, (k + 1) % 3]] for k in range(3)])
    links = coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(len(points),) * 2).tocsr()
    links.data[:] = 1
    count = np.maximum(np.asarray(links.sum(1)).ravel(), 1)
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
