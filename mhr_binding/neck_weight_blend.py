"""Blend the hard spine(37)/head(113) skin-weight seam around the neck while keeping the hold pose.

Same mechanics as arm_weight_blend (welded rows, Laplacian smoothing, top-k, rebind at animation 0 t=0), but
the region is the neck: rows dominated by the upper spine / neck / head chain within RINGS edge rings of a
hard edge between those joints, on both sides of the seam.
"""
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

from .arm_weight_blend import _overwrite
from .correspondence import _top_influences
from .export import _write_glb
from .glb import read_accessor, read_glb
from .skinning import blend_skin_matrices, evaluate_nodes, rebind_for_weights

NECK_JOINTS = (37, 110, 111, 113)
JUMP, AMOUNT, RINGS, ITERATIONS = .3, .5, 16, 200


def _rows(document, original, attributes):
    J = np.concatenate([read_accessor(document, original, attributes[k]).astype(np.int64)
                        for k in ("JOINTS_0", "JOINTS_1") if k in attributes], 1)
    W = np.concatenate([read_accessor(document, original, attributes[k])
                        for k in ("WEIGHTS_0", "WEIGHTS_1") if k in attributes], 1)
    return J, W


def _seam_edges(dense, dom, E):
    d = dense[E[:, 0]] - dense[E[:, 1]]
    main = np.stack([d.argmax(1), d.argmin(1)], 1)
    jump = np.abs(d).sum(1)
    return (jump > JUMP) & np.isin(main, NECK_JOINTS).all(1) & np.isin(dom, NECK_JOINTS)[E].all(1), main


def blend_neck_weights(src, dst):
    """Write `dst` with the neck seam blended; return a small report."""
    document, original = read_glb(src)
    binary = bytearray(original)
    node = [i for i, n in enumerate(document["nodes"]) if "mesh" in n][0]
    prims = document["meshes"][document["nodes"][node]["mesh"]]["primitives"]
    skin = document["skins"][0]
    nj = len(skin["joints"])
    counts = []
    for p in prims:
        J, W = _rows(document, original, p["attributes"])
        counts.append(np.isin(J[np.arange(len(J)), W.argmax(1)], NECK_JOINTS).sum())
    body = prims[int(np.argmax(counts))]
    a = body["attributes"]
    V = read_accessor(document, original, a["POSITION"]).astype(np.float64)
    N = read_accessor(document, original, a["NORMAL"]).astype(np.float64)
    F = read_accessor(document, original, body["indices"]).astype(np.int64).reshape(-1, 3)
    J, stored = _rows(document, original, a)
    W = stored.astype(np.float64)
    W /= W.sum(1, keepdims=True)
    k = J.shape[1]
    _, weld = np.unique(V, axis=0, return_inverse=True)
    weld = weld.ravel()
    n = weld.max() + 1
    dense = np.zeros((n, nj))
    np.add.at(dense, (np.repeat(weld, k), J.ravel()), W.ravel())
    dense /= dense.sum(1, keepdims=True)
    dom = dense.argmax(1)
    E = np.sort(np.concatenate((weld[F[:, [0, 1]]], weld[F[:, [1, 2]]], weld[F[:, [2, 0]]])), 1)
    E = np.unique(E[E[:, 0] != E[:, 1]], axis=0)
    seed_edges, main = _seam_edges(dense, dom, E)
    adj = csr_matrix((np.ones(2 * len(E)), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), shape=(n, n))
    region = np.zeros(n, bool)
    region[E[seed_edges].ravel()] = True
    for _ in range(RINGS):
        region |= adj @ region.astype(np.float64) > 0
    region &= np.isin(dom, NECK_JOINTS)
    ids = np.flatnonzero(region)
    ra = adj[ids]
    deg = np.maximum(np.asarray(ra.sum(1)), 1)
    blended = dense.copy()
    for _ in range(ITERATIONS):
        blended[ids] = (1 - AMOUNT) * blended[ids] + AMOUNT * (ra @ blended) / deg
    rj, rw = _top_influences(blended[ids], k)
    r = np.flatnonzero(region[weld])
    slot = np.searchsorted(ids, weld[r])
    NJ, NW = J.copy(), W.copy()
    NJ[r], NW[r] = rj[slot], rw[slot]
    written = stored.copy()
    written[r] = rw[slot]
    world, _ = evaluate_nodes(document, original, 0 if document.get("animations") else None, 0.)
    ibm = read_accessor(document, original, skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)
    M = np.stack([world[nd] @ ibm[j] for j, nd in enumerate(skin["joints"])])
    NV, NN = V.copy(), N.copy()
    NV[r], NN[r] = rebind_for_weights(V[r], N[r], blend_skin_matrices(J[r], W[r], M), blend_skin_matrices(NJ[r], NW[r], M))
    dt = read_accessor(document, original, a["JOINTS_0"]).dtype
    for i, key in enumerate(("JOINTS_0", "JOINTS_1")[:k // 4]):
        _overwrite(document, binary, a[key], NJ[:, 4 * i:4 * i + 4].astype(dt))
        _overwrite(document, binary, a[key.replace("JOINTS", "WEIGHTS")], written[:, 4 * i:4 * i + 4].astype("<f4"))
    st = NV.astype("<f4")
    _overwrite(document, binary, a["POSITION"], st)
    _overwrite(document, binary, a["NORMAL"], NN.astype("<f4"))
    document["accessors"][a["POSITION"]].update(min=st.min(0).tolist(), max=st.max(0).tolist())
    _write_glb(Path(dst), document, bytes(binary))
    after = np.zeros((n, nj))
    np.add.at(after, (np.repeat(weld, k), NJ.ravel()), NW.ravel())
    after /= np.bincount(weld, minlength=n)[:, None]
    ja = np.abs(after[E[:, 0]] - after[E[:, 1]]).sum(1)
    return {"neck_hard_edges_before": int(seed_edges.sum()),
            "neck_hard_edges_after": int(((ja > JUMP) & np.isin(main, NECK_JOINTS).all(1) & np.isin(dom, NECK_JOINTS)[E].all(1)).sum()),
            "region_vertices": int(len(ids)), "changed_rows": int(len(r)),
            "bind_shift_m_max": float(np.linalg.norm(NV[r] - V[r], axis=1).max(initial=0))}
