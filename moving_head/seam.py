"""The new face goes on for some millimetres under the generated skin around it. This keeps that hem under the skin."""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

DEPTH = 1.0e-3  # m below the skin
BESIDE, FAR = 2.5e-3, 8.0e-3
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
