"""Fit the GNM head to the surface of the generated head: landmarks first, then point to surface."""

import json

import numpy as np
from scipy.spatial import cKDTree

from . import say
from . import gnm


def fit_shape(folder, models):
    m = gnm.shape(models)
    c = np.load(folder + "/char.npz")
    d = np.load(folder + "/landmarks.npz")
    L = gnm.landmark_indices(models)
    G = dict(m.groups)
    np.savez(folder + "/groups.npz", **G)
    ev = m
    Z, E0 = np.zeros(253), np.zeros(383)
    T = ev(Z, E0)
    BI = np.stack([ev(np.eye(253)[k], E0) - T for k in range(170)], -1)
    BE = np.stack([ev(Z, np.eye(383)[k]) - T for k in range(350)], -1)
    B = np.concatenate([BI, BE], -1)
    lam = np.r_[np.full(170, 1.0), np.full(350, 4.0)] * 2e-4  # metres of residual per sigma
    xy = d["xy"][0]
    P = c["P"]
    px = np.clip(np.round(xy).astype(int), 0, 1023)
    Q = P[px[:, 1], px[:, 0]]
    sk = G["hockey_mask"][L] & G["skin_exterior"][L] & ~G["mouth_sock"][L] & ~G["eye_sockets"][L] & np.isfinite(Q).all(1)
    say("landmarks", len(L), "usable on skin", sk.sum())

    def umeyama(a, b, w):
        w = w / w.sum()
        ma, mb = w @ a, w @ b
        H = (b - mb).T @ ((a - ma) * w[:, None])
        U, S, Vt = np.linalg.svd(H)
        D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
        R = U @ D @ Vt
        s = np.trace(np.diag(S) @ D) / (w @ ((a - ma) ** 2).sum(1))
        return s, R, mb - s * R @ ma

    def solve(idx, tgt, nrm, w, x, it=1):
        for _ in range(it):
            cur = T[idx] + B[idx] @ x
            s, R, t = umeyama(cur, tgt, w)
            A = s * np.einsum("ab,nbk->nak", R, B[idx])
            y = tgt - (s * T[idx] @ R.T + t)
            if nrm is not None:
                A = np.einsum("na,nak->nk", nrm, A) * w[:, None]
                y = (nrm * y).sum(1) * w
            else:
                A = (A * w[:, None, None]).reshape(-1, B.shape[2])
                y = (y * w[:, None]).ravel()
            x = np.linalg.solve(A.T @ A + np.diag(lam**2 * len(idx) * (0.25 if nrm is not None else 0.5)), A.T @ y)
        return x, s, R, t

    x = np.zeros(B.shape[2])
    w = 1 / np.clip(d["sig"][0][sk], 1, 20)
    w /= w.mean()
    x, s, R, t = solve(L[sk], Q[sk], None, w, x, 8)
    r = np.linalg.norm(s * (T[L[sk]] + B[L[sk]] @ x) @ R.T + t - Q[sk], axis=1) * 1000
    say("landmark residual mm median/p90", np.median(r).round(2), np.percentile(r, 90).round(2), "scale", round(s, 3))
    face = np.flatnonzero(G["hockey_mask"] & G["skin_exterior"] & ~G["mouth_sock"] & ~G["eye_sockets"])
    kd = cKDTree(c["v"])
    F = m.triangles

    def normals(v):
        fn = np.cross(v[F[:, 1]] - v[F[:, 0]], v[F[:, 2]] - v[F[:, 0]])
        n = np.zeros_like(v)
        [np.add.at(n, F[:, k], fn) for k in range(3)]
        return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)

    def surf(v):
        n = normals(v)[face]
        dd, j = kd.query(v[face], k=12)
        cn = c["N"][j]
        ok = np.einsum("na,nka->nk", n, cn) > 0.5
        dd = np.where(ok, dd, 9)
        b = dd.argmin(1)
        a = np.arange(len(face))
        return c["v"][j[a, b]], cn[a, b], dd[a, b]

    def solve2(idx, tgt, nrm, x):
        # point-to-plane rows plus image-plane (x,y) rows of the lip and eye landmarks
        s, R, t = umeyama(T[idx] + B[idx] @ x, tgt, np.ones(len(idx)))
        A = np.einsum("na,nak->nk", nrm, s * np.einsum("ab,nbk->nak", R, B[idx]))
        y = (nrm * (tgt - (s * T[idx] @ R.T + t))).sum(1)
        A2 = (s * np.einsum("ab,nbk->nak", R, B[KI]))[:, :2].reshape(-1, B.shape[2])
        y2 = (KT - (s * T[KI] @ R.T + t)[:, :2]).ravel()
        w = LW
        x = np.linalg.solve(A.T @ A + w * A2.T @ A2 + np.diag(lam**2 * len(idx) * 0.25), A.T @ y + w * A2.T @ y2)
        return x, s, R, t

    kl = (
        (G["upper_lip"] | G["lower_lip"] | G["upper_lip_region"] | G["lower_lip_region"] | G["left_orbital_region"] | G["right_orbital_region"])[L]
        & G["skin_exterior"][L]
        & ~G["mouth_sock"][L]
        & ~G["eye_sockets"][L]
    )
    KI = L[kl]
    KT = np.stack(((xy[kl, 0] - 512) / float(c["S"]) + c["c"][0], (512 - xy[kl, 1]) / float(c["S"]) + c["c"][1]), 1)
    LW = 1.5
    for k in range(12):
        v = s * (T + B @ x) @ R.T + t
        q, n, dd = surf(v)
        good = dd < (0.012 if k < 5 else 0.008)
        x, s, R, t = solve2(face[good], q[good], n[good], x)
    v = s * (T + B @ x) @ R.T + t
    q, n, dd = surf(v)
    pd = np.abs(((v[face] - q) * n).sum(1)) * 1000
    ok = dd < 0.03
    say(
        "face verts",
        len(face),
        "matched",
        ok.mean().round(3),
        "point-to-surface mm median/p90/p99",
        *np.percentile(pd[ok], [50, 90, 99]).round(2),
        "scale",
        round(s, 3),
        "|id| rms",
        np.sqrt((x[:170] ** 2).mean()).round(2),
        "|ex| rms",
        np.sqrt((x[170:] ** 2).mean()).round(2),
    )
    for n_ in (
        "left_orbital_region",
        "right_orbital_region",
        "nose_region",
        "upper_lip_region",
        "lower_lip_region",
        "left_cheek_region",
        "chin_region",
        "forehead_region",
    ):
        a = G[n_][face] & ok
        say(f"  {n_:22s} median {np.median(pd[a]):.2f} p90 {np.percentile(pd[a],90):.2f}")
    np.savez(folder + "/fit.npz", x=x, s=s, R=R, t=t, v=v, face=face, q=q, n=n, dd=dd)
    Sp = float(c["S"])
    cc = c["c"]
    pr = np.stack(((v[L][:, 0] - cc[0]) * Sp + 512, 512 - (v[L][:, 1] - cc[1]) * Sp), 1)
    mm = 1000 / Sp
    lip = (G["upper_lip"] | G["lower_lip"] | G["upper_lip_region"] | G["lower_lip_region"])[L] & ~G["mouth_sock"][L]
    eye = (G["left_orbital_region"] | G["right_orbital_region"])[L]
    el = np.linalg.norm(pr - xy, axis=1) * mm
    tg = np.linalg.norm(d["xy"][1] - xy, axis=1) * mm
    M = dict(
        p2s_median_mm=float(np.median(pd[ok])),
        p2s_p90_mm=float(np.percentile(pd[ok], 90)),
        matched=float(ok.mean()),
        id_rms=float(np.sqrt((x[:170] ** 2).mean())),
        lip_err_mm=float(np.median(el[lip])),
        eye_err_mm=float(np.median(el[eye])),
        paint_vs_geometry_lip_mm=float(np.median(tg[lip])),
        paint_vs_geometry_eye_mm=float(np.median(tg[eye])),
        scale=float(s),
    )
    M["pass"] = bool(M["p2s_median_mm"] <= 1 and M["p2s_p90_mm"] <= 2.5 and M["matched"] >= 0.95 and M["id_rms"] <= 1.5 and M["lip_err_mm"] <= 2.5)
    json.dump(M, open(folder + "/metrics.json", "w"), indent=1)
    return M
