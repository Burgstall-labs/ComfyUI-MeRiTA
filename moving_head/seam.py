"""The new face goes on for some millimetres under the generated skin around it. This keeps that hem under the skin."""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

DEPTH = 1.0e-3  # m below the skin
BESIDE, FAR = 2.5e-3, 8.0e-3
THIN = 6.0e-3  # m: skin and what lies this close behind it move together
INSIDE = np.array([(a, b, 5 - a - b) for a in range(6) for b in range(6 - a)]) / 5.0  # places in a triangle


def tuck(points, normals, depth, skin, skin_normals):
    """How far (m) each point must go inwards to lie depth below the skin around it. Skin that faces another way, like the inner shell of a generated head, does not count"""
    d, j = cKDTree(skin).query(points, k=48, distance_upper_bound=FAR, workers=8)
    found = np.isfinite(d)
    j = np.where(found, j, 0)
    way = skin[j] - points[:, None]
    height = (way * normals[:, None]).sum(-1)
    aside = np.sqrt(np.maximum((way**2).sum(-1) - height**2, 0))
    found &= (aside < BESIDE) & ((skin_normals[j] * normals[:, None]).sum(-1) > 0.3)
    found &= aside < np.maximum(np.where(found, aside, np.inf).min(1, keepdims=True) + 0.6e-3, 1.2e-3)  # what lies above it, not further to the side
    lowest = np.where(found, height, np.inf).min(1)
    return np.where(found.any(1), np.clip(depth - lowest, 0, FAR), 0)


def tuck_faces(points, normals, depth, faces, skin, skin_normals):
    """The same for whole triangles: their corners go inwards until no place on them comes through the skin"""
    mix = lambda x: np.einsum("sk,fk...->fs...", INSIDE, x[faces]).reshape(-1, *x.shape[1:])
    n = mix(normals)
    need = tuck(mix(points), n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9), mix(depth), skin, skin_normals).reshape(len(faces), -1)
    out = np.zeros(len(points))
    for k in range(3):
        np.maximum.at(out, faces[:, k], np.where(INSIDE[:, k] > 0.3, need, 0).max(1))
    return out


def mend(faces, kept, covered):
    """The cut for the new face is one piece. Smaller pieces beside it are holes: the underside of an ear lobe faces away from the model as the inner
    shell of the head does. faces: of welded points; kept, covered (under the new face): per triangle -> kept with the holes closed"""
    gone = np.flatnonzero(~kept)
    if not len(gone):
        return kept
    edges = np.sort(faces[gone][:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    edge = np.unique(edges, axis=0, return_inverse=True)[1].ravel()
    n = len(gone) + edge.max() + 1
    piece = connected_components(coo_matrix((np.ones(len(edge)), (np.repeat(np.arange(len(gone)), 3), len(gone) + edge)), shape=(n, n)), directed=False)[1][: len(gone)]
    size = np.bincount(piece)
    back = (np.bincount(piece, covered[gone]) < 0.5 * size) & (np.arange(len(size)) != size.argmax())
    out = kept.copy()
    out[gone[back[piece]]] = True
    return out


def other_side(points, faces, of):
    """The nearest point that faces the opposite way, as on the two sides of a thin sheet -> pairs of points. of: indices of the points that look for one"""
    a, b, c = (points[faces[:, k]] for k in range(3))
    n = np.stack([np.bincount(faces.ravel(), np.repeat(x, 3), len(points)) for x in np.cross(b - a, c - a).T], 1)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-15)
    d, j = cKDTree(points).query(points[of], k=24, distance_upper_bound=THIN, workers=8)
    opposite = np.isfinite(d) & (np.einsum("nka,na->nk", n[np.where(np.isfinite(d), j, 0)], n[of]) < -0.3)
    found = np.flatnonzero(opposite.any(1))
    return np.stack((of[found], j[found, opposite[found].argmax(1)]), 1)


def ease(moves, faces, points, free):
    """Lets a movement run out evenly between places that already have theirs: under a dropping jaw the skin of the neck would otherwise be pushed over itself and end in a jagged fold.
    moves: (K, N, 3), one for each shape; free: (N) points that get their movement from those around them -> moves.
    What lies close behind the skin is joined to it, also when no triangle does that: one would come through the other"""
    same = np.unique(np.round(points * 1e5).astype(np.int64), axis=0, return_inverse=True)[1].ravel()  # doubled along texture seams
    n = same.max() + 1
    loose = np.bincount(same, free, n) > 0
    f = same[faces]
    e = np.unique(np.sort(np.concatenate((f[:, :2], f[:, 1:], f[:, [2, 0]])), axis=1), axis=0)
    e = e[(e[:, 0] != e[:, 1]) & loose[e].any(1)]
    if not len(e):
        return moves
    count = np.bincount(same, minlength=n)
    mean = lambda x: np.stack([np.bincount(same, x[:, k], n) for k in range(3)], 1) / count[:, None]
    at = mean(points)
    e = np.unique(np.sort(np.concatenate((e, other_side(at, f, np.flatnonzero(loose)))), axis=1), axis=0)
    w = 1 / np.maximum(np.linalg.norm(at[e[:, 0]] - at[e[:, 1]], axis=1), 1e-5)
    link = coo_matrix((np.r_[w, w], (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n)).tocsr()
    held = connected_components(link, directed=False)[1]
    loose &= np.isin(held, held[~loose])  # a piece that touches nothing keeps what it has
    i, o = np.flatnonzero(loose), np.flatnonzero(~loose)
    degree = np.asarray(link.sum(1)).ravel()
    solve = splu((coo_matrix((degree[i], (np.arange(len(i)),) * 2), shape=(len(i),) * 2) - link[i][:, i]).tocsc()).solve
    out, back = moves.copy(), np.full(n, -1)
    back[i] = np.arange(len(i))
    mine = np.flatnonzero(back[same] >= 0)
    for k in range(len(moves)):
        out[k][mine] = solve(link[i][:, o] @ mean(moves[k].astype("f8"))[o])[back[same[mine]]]
    return out
