"""Fit the expression of every clip frame to its own 2D landmarks, with the character's photo shape."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rn

from . import gnm, say

try:
    from threadpoolctl import threadpool_limits
except ImportError:  # only slower
    threadpool_limits = lambda limits: nullcontext()


def fit_clip(clip, photo_fit, groups, models, lips=1.0, brows=1.0, prior=2.5):
    m = gnm.shape(models)
    ev = lambda e: m(None, e)
    L = gnm.landmark_indices(models)
    G = np.load(groups)
    d = dict(clip)
    p = np.load(photo_fit)
    V = p["v"]
    c0 = p["c0"]
    D = float(p["D"])
    use = (G["skin_exterior"] & G["hockey_mask"])[L] & ~G["mouth_sock"][L]
    say("landmarks used", int(use.sum()))
    Li = L[use]
    # LIPS>1 trusts the lip landmarks more than the rest of the face, so that speech keeps its full range
    lipw = np.where((G["upper_lip"] | G["lower_lip"])[Li], lips, 1.0)
    Z = np.zeros(383)
    T = ev(Z)
    nE = 350
    # BROWS>1 does the same for the brow band: between the lid fold and the forehead, as wide as the brows
    ic = [T[G[k] & G["irises"]].mean(0) for k in ("left_eye", "right_eye")]
    mid = (ic[0] + ic[1]) / 2
    hw = abs(ic[0][0] - mid[0])
    bx = np.abs(T[Li][:, 0] - mid[0]) / hw
    by = (T[Li][:, 1] - mid[1]) / hw
    brow = (bx < 1.8) & (by > 0.42) & (by < 1.05) & ~G["eyes"][Li]
    lipw = np.where(brow, brows, lipw)
    say("brow landmarks", int(brow.sum()))
    B = np.stack([(ev(np.eye(383)[k]) - T)[Li] for k in range(nE)], -1)
    e0 = d["exp"][:, :nE].astype(float)
    e0 = e0 - np.median(e0[:5], 0)
    xy = d["xy"][:, use].astype(float)
    sg = d["sig"][:, use].astype(float)

    def proj(q, X):
        Y = (X - c0) @ Rn.from_rotvec(q[:3]).as_matrix().T
        k = np.exp(q[3]) / (1 - Y[:, 2] / D)
        return np.stack((Y[:, 0] * k + q[4], -Y[:, 1] * k + q[5]), 1)

    S0 = np.log(np.ptp(xy[0], 0)[1] / np.ptp(V[Li], 0)[1])
    PR = prior

    def solve(t, base, e, q, its):
        for _ in range(its):
            X = V[Li] + B @ e
            S = np.exp(q[3])
            noise = np.maximum(sg[t], 0.0007 * S) * 1.8
            q = least_squares(lambda a: ((proj(a, X) - xy[t]) / noise[:, None]).ravel(), q, loss="soft_l1").x
            R = Rn.from_rotvec(q[:3]).as_matrix()
            r = xy[t] - proj(q, X)
            S = np.exp(q[3])
            h = lipw / noise * np.minimum(1, 0.003 * S / np.maximum(np.linalg.norm(r, axis=1), 1e-9)) ** 0.5
            Y = (X - c0) @ R.T
            J = np.einsum("ab,nbk->nak", R, B)[:, :2] * (S / (1 - Y[:, 2] / D))[:, None, None]
            J[:, 1] *= -1
            A = (J * h[:, None, None]).reshape(-1, nE)
            y = (r * h[:, None]).ravel() + A @ (e - base)
            e = base + np.linalg.solve(A.T @ A + np.eye(nE) * PR**2, A.T @ y)
        return e, q, np.median(np.linalg.norm(xy[t] - proj(q, V[Li] + B @ e), axis=1)) / np.exp(q[3]) * 1000

    def one(t):
        return solve(t, e0[t], e0[t], np.r_[0, 0, 0, S0, xy[t].mean(0)], 5)

    shown = np.linspace(0, len(xy) - 1, 4).astype(int)
    before = [
        np.median(
            np.linalg.norm(
                xy[t]
                - proj(
                    least_squares(lambda a: (proj(a, V[Li] + B @ e0[t]) - xy[t]).ravel(), np.r_[0, 0, 0, S0, xy[t].mean(0)], loss="soft_l1").x,
                    V[Li] + B @ e0[t],
                ),
                axis=1,
            )
        )
        for t in shown
    ]
    # one frame per thread: matrix routines that start threads of their own would only wait for each other (minutes instead of seconds)
    with threadpool_limits(limits=1), ThreadPoolExecutor(8) as ex:
        r = list(ex.map(one, range(len(xy))))
    E = np.stack([a[0] for a in r])
    er = np.array([a[2] for a in r])
    sc = np.exp([a[1][3] for a in r])
    n = np.median(E[:5], 0)
    X = np.zeros_like(d["exp"])
    X[:, :nE] = E
    say(
        "median landmark error mm before",
        np.round(np.array(before) / sc[shown] * 1000, 2),
        "after",
        er[shown].round(2),
        "worst",
        er.max().round(2),
        "neutral-frame expression rms",
        round(float(np.sqrt((n**2).mean())), 3),
        "jitter",
        round(float(np.abs(np.diff(E, 2, axis=0)).mean() / max(np.abs(np.diff(e0, 2, axis=0)).mean(), 1e-9)), 2),
    )
    d["exp"] = X.astype("f4")
    d["head"] = np.stack([a[1] for a in r])
    return d
