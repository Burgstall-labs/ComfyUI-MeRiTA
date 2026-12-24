"""Shading normals that disagree with the surface are replaced by the surface's own.

Some normals of the new face are upside down, which shows as dark spots, and loose crumbs of the generated surface stick out through it."""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from . import say
from .glb_edit import Writer, accessor, load
from .head_mesh import head_joint, head_top, joint_places

LIM = 12.0  # degrees


def face_normals(d, b, w):
    """Normals of the new face that point away from its own surface (some are upside down) show as dark spots."""
    m = next((m for m in d["meshes"] if m.get("name") == "gnm_face"), None)
    if m is None:
        return 0
    y = m["primitives"][1]
    v = accessor(d, b, y["attributes"]["POSITION"]).astype(float)
    n = accessor(d, b, y["attributes"]["NORMAL"]).astype(float)
    f = accessor(d, b, y["indices"]).reshape(-1, 3).astype(int)
    k = np.unique(np.round(v, 6), axis=0, return_inverse=True)[1].ravel()
    c = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    c /= np.maximum(np.linalg.norm(c, axis=1, keepdims=True), 1e-15)
    G = np.stack([np.bincount(k[f].ravel(), weights=np.repeat(c[:, i], 3), minlength=k.max() + 1) for i in range(3)], 1)[k]
    l = np.linalg.norm(G, axis=1)
    G /= np.maximum(l[:, None], 1e-9)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    bad = (l > 1e-3) & ((n * G).sum(1) < np.cos(np.radians(25)))
    y["attributes"]["NORMAL"] = w.accessor(np.where(bad[:, None], G, n).astype("float32"), "VEC3", 34962)
    say("face normals corrected", int(bad.sum()))
    return int(bad.sum())


def islands(d, b, w):
    """Loose spots of the generated surface that stick out through the new face, away from the seam, go under it."""
    m = next((m for m in d["meshes"] if m.get("name") == "gnm_face"), None)
    if m is None:
        return 0
    o, y = m["primitives"][0], m["primitives"][1]
    O = accessor(d, b, o["attributes"]["POSITION"]).astype(float)
    OF = accessor(d, b, o["indices"]).reshape(-1, 3).astype(int)
    Y = accessor(d, b, y["attributes"]["POSITION"]).astype(float)
    YF = accessor(d, b, y["indices"]).reshape(-1, 3).astype(int)
    r = np.random.default_rng(0).dirichlet((1, 1, 1), (24, len(YF)))
    P = (Y[YF][None] * r[..., None]).sum(2).reshape(-1, 3)
    n = np.cross(Y[YF[:, 1]] - Y[YF[:, 0]], Y[YF[:, 2]] - Y[YF[:, 0]])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-15)
    N = np.tile(n, (24, 1))
    dd, j = cKDTree(P).query(O, workers=8)
    h = ((O - P[j]) * N[j]).sum(1)
    over = (dd < 0.004) & (np.abs(h) > 0.8 * dd)
    vis = ~over | (h > -0.0001)
    _, wi = np.unique(np.round(O, 6), axis=0, return_inverse=True)
    wi = wi.ravel()
    e = np.concatenate([OF[:, [0, 1]], OF[:, [1, 2]], OF[:, [2, 0]]])
    e = e[vis[e].all(1)]
    c = connected_components(coo_matrix((np.ones(len(e)), (wi[e[:, 0]], wi[e[:, 1]])), shape=(wi.max() + 1,) * 2), directed=False)[1][wi]
    # a spot counts as loose when all of it lies over the face and it is small
    k = c.max() + 1
    allover = np.bincount(c[vis], weights=over[vis], minlength=k) == np.bincount(c[vis], minlength=k)
    ids = np.flatnonzero(vis & over & allover[c])
    ex = {x: np.linalg.norm(np.ptp(O[ids[c[ids] == x]], axis=0)) for x in np.unique(c[ids])}
    mv = ids[[ex[x] < 0.012 for x in c[ids]]] if len(ids) else ids
    X = O.copy()
    X[mv] -= N[j[mv]] * (h[mv] + 0.0008)[:, None]
    o["attributes"]["POSITION"] = w.accessor(X.astype("float32"), "VEC3", 34962, True)
    say("loose spots pressed under the face:", len({c[x] for x in mv}), "vertices", len(mv))
    return len(mv)


def fix_surface(src, out):
    d, b = load(src)
    q = d["meshes"][0]["primitives"][0]
    A = q["attributes"]
    v = accessor(d, b, A["POSITION"]).astype(float)
    n = accessor(d, b, A["NORMAL"]).astype(float)
    f = accessor(d, b, q["indices"]).reshape(-1, 3).astype(int)
    _, wi = np.unique(np.round(v, 6), axis=0, return_inverse=True)
    wi = wi.ravel()
    wf = wi[f]
    c = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    # weight = corner angle: independent of how the surface is cut into triangles
    G = np.zeros((wi.max() + 1, 3))
    e = lambda i, j: (lambda x: x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-15))(v[f[:, j]] - v[f[:, i]])
    cu = c / np.maximum(np.linalg.norm(c, axis=1, keepdims=True), 1e-15)
    for i, j, k in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        an = np.arccos(np.clip((e(i, j) * e(i, k)).sum(1), -1, 1))
        for a in range(3):
            G[:, a] += np.bincount(wf[:, i], weights=cu[:, a] * an, minlength=len(G))
    gn = G[wi]
    l = np.linalg.norm(gn, axis=1)
    used = np.zeros(len(v), bool)
    used[f.ravel()] = True
    good = used & (l > 1e-3)
    gn /= np.maximum(l[:, None], 1e-12)
    nl = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    ang = np.degrees(np.arccos(np.clip((nl * gn).sum(1), -1, 1)))
    # only where the surface itself is smooth (its direction agrees with its 5 mm neighbourhood) and only on the neck: no hair, folds or cloth
    JI = np.hstack([accessor(d, b, A[k]).astype(int) for k in ("JOINTS_0", "JOINTS_1") if k in A])
    WE = np.hstack([accessor(d, b, A[k]).astype(float) for k in ("WEIGHTS_0", "WEIGHTS_1") if k in A])
    WE /= np.maximum(WE.sum(1, keepdims=True), 1e-9)
    top, hj = head_top(v, JI, WE, joint_places(d, b)), head_joint(v, JI, WE)
    hw = (WE * (JI == hj)).sum(1)
    z_ = np.flatnonzero(good & (v[:, 1] > top - 0.36) & (hw > 0.03) & (hw < 0.985))
    nb = cKDTree(v[z_]).query(v[z_], k=48, workers=8)[1]
    gz = gn[z_]
    same = (gz[nb] * gz[:, None]).sum(-1) > 0.2
    mean = (gz[nb] * same[..., None]).sum(1) / np.maximum(same.sum(1), 1)[:, None]
    agree = np.linalg.norm(mean, axis=1) * (same.sum(1) >= 10)
    # the neck has an inner wall too: only neighbours facing the same way
    dv = ang[z_]
    bad = np.zeros(len(v), bool)
    bad[z_] = (agree > 0.9) & (dv > LIM)
    new = np.where(bad[:, None], gn, n)
    neck = good & (v[:, 1] < top - 0.15) & (v[:, 1] > top - 0.27)
    w = Writer(d, b)
    islands(d, b, w)
    face_normals(d, b, w)
    A["NORMAL"] = w.accessor(new.astype("float32"), "VEC3", 34962)
    w.save(out)
    say(
        "replaced",
        int(bad.sum()),
        "of",
        int(good.sum()),
        "| neck zone: replaced",
        int((bad & neck).sum()),
        "of",
        int(neck.sum()),
        "worst angle",
        round(float(ang[neck].max())),
        "p99",
        round(float(np.percentile(ang[neck], 99)), 1),
        "| elsewhere p99",
        round(float(np.percentile(ang[good & ~neck], 99)), 1),
        "| below the neck replaced",
        int((bad & (v[:, 1] < top - 0.27)).sum()),
    )
