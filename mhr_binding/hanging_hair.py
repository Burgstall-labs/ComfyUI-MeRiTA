"""Long hair between the head and the back: the further a surface hangs from the neck, the wider the change from the bones of the head to the bones of the trunk.

The weights come from the nearest point of the bare body. For hair that hangs 15 cm behind the neck that point jumps from the skull to the back, so that the upper part
follows the head, the lower part the back, and a fold opens between them. When the head turns, a surface moves by the angle times its distance from the neck; so the change
has to take about that distance as well.
"""

import numpy as np
from scipy.sparse import csr_matrix, diags
from scipy.sparse.csgraph import dijkstra
from scipy.sparse.linalg import splu

CELL = 0.008  # m: the change is worked out on cells of this size
FAR = 0.10  # m from the axis of the neck: nearer than that is skin or a collar
STEEP = 2.5  # a change so many times steeper than one over that distance is a step
LEAST = 40  # so many steep places are a fold, fewer are noise
ABOVE, BELOW = 0.35, 1.2  # how far the change reaches from the step, in distances from the neck


def spread(weights, points, edges, head, low, high):
    """weights: (N, joints) rows that sum to 1; points: (N, 3), y up; edges: (M, 2); head: which joints belong to neck and head;
    low, high: the ends of the neck -> new weights, which rows changed"""
    n = len(points)
    same = np.zeros(n, bool)
    cell = np.floor(points / CELL).astype(np.int64)
    _, cell = np.unique(cell, axis=0, return_inverse=True)
    cell = cell.ravel()
    m = cell.max() + 1
    count = np.bincount(cell, minlength=m)
    gather = csr_matrix((1.0 / count[cell], (cell, np.arange(n))), shape=(m, n))
    middle, coarse = gather @ points, gather @ weights
    pair = np.sort(cell[edges], 1)
    pair = np.unique(pair[pair[:, 0] != pair[:, 1]], axis=0)
    length = np.linalg.norm(middle[pair[:, 0]] - middle[pair[:, 1]], axis=1)
    share = coarse[:, head].sum(1)
    along = np.clip((middle[:, 1] - low[1]) / max(high[1] - low[1], 1e-6), 0, 1)[:, None]
    lever = np.linalg.norm((middle - (low + along * (high - low)))[:, [0, 2]], axis=1)
    reach = lever[pair].mean(1)
    step = np.abs(share[pair[:, 0]] - share[pair[:, 1]]) / np.maximum(length, CELL / 2) * reach
    steep = (step > STEEP) & (reach > FAR)
    if steep.sum() < LEAST:
        return weights, same
    seeds = np.unique(pair[steep])
    graph = csr_matrix((np.r_[length, length], (np.r_[pair[:, 0], pair[:, 1]], np.r_[pair[:, 1], pair[:, 0]])), shape=(m, m))
    away, _, seed = dijkstra(graph, indices=seeds, limit=BELOW * lever[seeds].max(), min_only=True, return_predecessors=True)
    near = np.flatnonzero(np.isfinite(away))
    up = middle[near, 1] > middle[seed[near], 1]
    inside = np.zeros(m, bool)
    inside[near] = away[near] < np.where(up, ABOVE, BELOW) * lever[seed[near]]
    ids = np.flatnonzero(inside)
    links = csr_matrix((np.ones(2 * len(pair)), (np.r_[pair[:, 0], pair[:, 1]], np.r_[pair[:, 1], pair[:, 0]])), shape=(m, m))[ids]
    # between its ends the change runs evenly: every cell is the mean of the cells around it
    used = np.flatnonzero(coarse.any(0))
    system = (diags(np.asarray(links.sum(1)).ravel() + 1e-6) - links[:, ids]).tocsc()
    even = splu(system).solve(np.asarray(links @ (coarse[:, used] * ~inside[:, None])) + 1e-6 * coarse[np.ix_(ids, used)])
    coarse[np.ix_(ids, used)] = np.clip(even, 0, 1)
    # back to the vertices, smoothly over the borders of the cells
    rows = inside[cell]
    around = csr_matrix((np.ones(2 * len(edges)), (np.r_[edges[:, 0], edges[:, 1]], np.r_[edges[:, 1], edges[:, 0]])), shape=(n, n))[np.flatnonzero(rows)]
    degree = np.maximum(np.asarray(around.sum(1)), 1)
    out = weights.copy()
    out[rows] = coarse[cell[rows]]
    for _ in range(12):
        out[rows] = 0.5 * out[rows] + 0.5 * np.asarray(around @ out) / degree
    out[rows] /= out[rows].sum(1, keepdims=True)
    return out, rows


def follow_surface(points, normals, faces, weld):
    """A step in the weights was a ledge when the normals were worked out. Where they are more than 30 degrees off the surface as it is now they are taken from it.
    weld: which vertices are one place"""
    t = points[faces]
    cross = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    n = weld.max() + 1
    total = np.stack([np.bincount(weld[faces].ravel(), np.repeat(cross[:, k], 3), n) for k in range(3)], 1)
    area = np.bincount(weld[faces].ravel(), np.repeat(np.linalg.norm(cross, axis=1), 3), n)
    size = np.linalg.norm(total, axis=1)
    sure = size > 0.7 * area  # not where two sheets lie on each other or at a sharp edge
    surface = (total / np.maximum(size, 1e-30)[:, None])[weld]
    wrong = sure[weld] & (size[weld] > 0) & ((normals * surface).sum(1) < np.cos(np.radians(30)))
    return np.where(wrong[:, None], surface, normals)
