"""One GNM head shape for the front and both profile portraits: shared shape, own camera per picture."""

import json

import numpy as np
from PIL import Image
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rn

from . import say
from . import gnm
from .iris import ring
from .raster import raster, shade


def lid_edges(points, G):
    """the points at the very edges of the eyelids; a small error there changes the look of the eyes the most"""
    return cKDTree(points[0][G["eyes"]]).query(points[1])[0] < 0.0035


def photo_fit(portraits, landmarks, folder, models, lids=2.5):
    m = gnm.shape(models)
    F = m.triangles
    G = np.load(folder + "/groups.npz")
    L = gnm.landmark_indices(models)
    ev = m
    Z, E0 = np.zeros(253), np.zeros(383)
    T = ev(Z, E0)
    B = np.concatenate(
        [np.stack([ev(np.eye(253)[k], E0) - T for k in range(170)], -1), np.stack([ev(Z, np.eye(383)[k]) - T for k in range(350)], -1)], -1
    )
    pri = np.r_[np.ones(170), np.full(350, 2.5)]
    use = G["skin_exterior"][L] & G["hockey_mask"][L] & ~G["mouth_sock"][L] & ~G["eye_sockets"][L]
    Li = L[use]
    names = ["front", "right", "left"]
    views = [(n, landmarks[n]["xy"][use], np.clip(landmarks[n]["sig"][use], 1.5, 40)) for n in names]
    edge = np.where(lid_edges((T, T[Li]), G), lids, 1.0)
    say("landmarks per view", len(Li), "at the edges of the lids", int((edge > 1).sum()))
    D = 3.5
    c0 = T[Li].mean(0)

    def proj(p, X):
        Y = (X - c0) @ Rn.from_rotvec(p[:3]).as_matrix().T
        k = np.exp(p[3]) / (1 - Y[:, 2] / D)
        return np.stack((Y[:, 0] * k + p[4], -Y[:, 1] * k + p[5]), 1)

    def normals(v):
        fn = np.cross(v[F[:, 1]] - v[F[:, 0]], v[F[:, 2]] - v[F[:, 0]])
        n = np.zeros_like(v)
        [np.add.at(n, F[:, k], fn) for k in range(3)]
        return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)

    def cost(p, X, xy, w):
        return ((proj(p, X) - xy) * w[:, None]).ravel()

    yaw = {"front": (0,), "right": (np.pi / 2, -np.pi / 2), "left": (np.pi / 2, -np.pi / 2)}
    P = []
    x = np.zeros(520)
    for n, xy, sg in views:
        b = min(
            (least_squares(cost, [0, y, 0, np.log(4500), *xy.mean(0)], args=(T[Li], xy, 1 / sg), loss="soft_l1") for y in yaw[n]),
            key=lambda r: r.cost,
        )
        P.append(b.x)
    for it in range(14):
        X = T[Li] + B[Li] @ x
        N = normals(T + B @ x)[Li]
        AA = np.diag(pri**2)
        bb = np.zeros(520)
        for v, (n, xy, sg) in enumerate(views):
            R = Rn.from_rotvec(P[v][:3]).as_matrix()
            vis = (N @ R.T)[:, 2] > (-0.05 if n != "front" else 0.05)
            w = vis / np.maximum(sg, 3.0)
            P[v] = least_squares(cost, P[v], args=(X, xy, w), loss="soft_l1").x
            R = Rn.from_rotvec(P[v][:3]).as_matrix()
            r = xy - proj(P[v], X)
            rn = np.linalg.norm(r, axis=1)
            h = w * np.minimum(1, 9 / np.maximum(rn, 1e-6)) ** 0.5 * 0.55 * edge
            S = np.exp(P[v][3])
            Y = (X - c0) @ R.T
            k = (S / (1 - Y[:, 2] / D))[:, None, None]
            J = np.einsum("ab,nbk->nak", R, B[Li])[:, :2] * k
            J[:, 1] *= -1
            A = (J * h[:, None, None]).reshape(-1, 520)
            y = (r * h[:, None]).ravel() + A @ x
            AA += A.T @ A
            bb += A.T @ y
        x = np.linalg.solve(AA, bb)
    X = T[Li] + B[Li] @ x
    rep = {}
    for v, (n, xy, sg) in enumerate(views):
        R = Rn.from_rotvec(P[v][:3]).as_matrix()
        vis = (normals(T + B @ x)[Li] @ R.T)[:, 2] > 0.05
        e = np.linalg.norm(proj(P[v], X) - xy, axis=1) / np.exp(P[v][3]) * 1000
        rep[n] = dict(
            median_mm=round(float(np.median(e[vis])), 2),
            p90_mm=round(float(np.percentile(e[vis], 90)), 2),
            rot_deg=np.degrees(P[v][:3]).round(1).tolist(),
        )
    rep["id_rms"] = round(float(np.sqrt((x[:170] ** 2).mean())), 2)
    rep["ex_rms"] = round(float(np.sqrt((x[170:] ** 2).mean())), 2)
    say(json.dumps(rep))
    V = T + B @ x
    np.savez(
        folder + "/photo_fit.npz",
        v=V,
        x=x,
        P=np.array(P),
        c0=c0,
        D=D,
        Li=Li,
        names=names,
        iris=np.stack([ring(landmarks["front"]["xy"][G[eye][L]]) for eye in ("left_eye", "right_eye")]),
        **{"xy_" + n: xy for n, xy, _ in views},
        **{"sig_" + n: s for n, _, s in views},
    )
    # overlay for the eye
    o = []
    for v, (n, xy, _) in enumerate(views):
        im = np.asarray(portraits[n]).astype(float) / 255
        K = G["hockey_mask"][F].all(1) | G["eyes"][F].all(1)
        f = F[K]
        R = Rn.from_rotvec(P[v][:3]).as_matrix()
        p = proj(P[v], V)
        z = ((V - c0) @ R.T)[:, 2]
        fid, bb_ = raster(p[f], z[f], 1024, 1024)
        k = fid >= 0
        nn = normals(V) @ R.T
        sh = shade((nn[f[fid[k]]] * bb_[k][..., None]).sum(1))
        q = im.copy()
        q[k] = sh[:, None]
        o += [np.hstack([im, q])]
    Image.fromarray((np.clip(np.hstack(o), 0, 1) * 255).astype("u1")).resize((2400, 400)).save(folder + "/photo_fit.png")
    return rep
