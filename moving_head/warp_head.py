"""Bend the generated head to the head shape measured from the portraits."""

import numpy as np
from scipy.spatial import cKDTree

from . import say
from .glb_edit import Writer, accessor, load


def warp_head(src, folder, out):
    d, b = load(src)
    a = d["meshes"][0]["primitives"][0]["attributes"]
    V = accessor(d, b, a["POSITION"]).astype("f8")
    N = accessor(d, b, a["NORMAL"]).astype("f8")
    Fa = accessor(d, b, d["meshes"][0]["primitives"][0]["indices"]).reshape(-1, 3).astype(int)
    G = np.load(folder + "/groups.npz")
    p = np.load(folder + "/photo_fit.npz")
    old = np.load(folder + "/first_wrap.npy")
    X = p["v"]
    hm = np.flatnonzero(G["hockey_mask"] & G["skin_exterior"])

    def umeyama(a, b):
        ma, mb = a.mean(0), b.mean(0)
        U, S, Vt = np.linalg.svd((b - mb).T @ (a - ma))
        D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
        R = U @ D @ Vt
        s = np.trace(np.diag(S) @ D) / ((a - ma) ** 2).sum()
        return s, R, mb - s * R @ ma

    s, R, t = umeyama(X[hm], old[hm])
    Y = s * X @ R.T + t
    D = (Y - old)[hm]
    say(
        "scale",
        round(s, 4),
        "pitch deg",
        round(float(np.degrees(np.arcsin(R[2, 1]))), 1),
        "shape change mm median/p95/max",
        np.percentile(np.linalg.norm(D, axis=1) * 1000, (50, 95, 100)).round(1),
    )
    top = V[:, 1].max()
    ids = np.flatnonzero(V[:, 1] > top - 0.42)
    dd, j = cKDTree(old[hm]).query(V[ids], k=48, workers=8)
    sg = 0.004 + 0.5 * dd[:, :1]
    w = np.exp(-(dd**2 - dd[:, :1] ** 2) / (2 * sg**2))
    w /= w.sum(1, keepdims=True)
    sm = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))
    fade = 1 - sm((dd[:, 0] - 0.015) / 0.11)
    move = np.einsum("nk,nka->na", w, D[j]) * fade[:, None]
    V2 = V.copy()
    V2[ids] += move
    wl = np.unique(np.round(V, 6), axis=0, return_inverse=True)[1].ravel()
    mk = np.zeros(len(V), bool)
    mk[ids] = True
    Fh = Fa[mk[Fa].all(1)]

    def gn(v):
        n = np.zeros((wl.max() + 1, 3))
        fn = np.cross(v[Fh[:, 1]] - v[Fh[:, 0]], v[Fh[:, 2]] - v[Fh[:, 0]])
        [np.add.at(n, wl[Fh[:, k]], fn) for k in range(3)]
        n = n[wl]
        return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20)

    N2 = N.copy()
    q = N[ids] + gn(V2)[ids] - gn(V)[ids]
    N2[ids] = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-9)
    say("moved verts", (np.linalg.norm(move, axis=1) > 1e-5).sum(), "max mm", round(np.linalg.norm(move, axis=1).max() * 1000, 1))
    for k, x in (("POSITION", V2), ("NORMAL", N2)):
        ac = d["accessors"][a[k]]
        o = d["bufferViews"][ac["bufferView"]].get("byteOffset", 0) + ac.get("byteOffset", 0)
        y = x.astype("<f4")
        b[o : o + y.nbytes] = y.tobytes()
        if k == "POSITION":
            ac.update(min=y.min(0).tolist(), max=y.max(0).tolist())
    Writer(d, b).save(out)
    np.savez(out.replace(".glb", ".npz"), s=s, R=R, t=t, v=Y)
