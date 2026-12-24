"""Tongue colour from its shape: pale rough top, darker middle groove, smooth red sides and underside; towards the throat it gets as dark as the mouth around it."""

import cv2
import numpy as np
from PIL import Image

from .raster import raster


def bake(v, n, F, G, uv, path, R=1024):
    s = G["tongue"][F].all(1)
    f = F[s]
    u = uv[s].astype("f8") % 1.0
    lo = u.reshape(-1, 2).min(0)
    hi = u.reshape(-1, 2).max(0)
    u = (u - lo) / (hi - lo) * 0.96 + 0.02
    p = np.stack((u[..., 0], 1 - u[..., 1]), -1) * R - 0.5
    fid, b = raster(p, np.zeros((len(f), 3)), R, R)
    k = fid >= 0
    q = f[fid[k]]
    P = (v[q] * b[k][..., None]).sum(1)
    N = (n[q] * b[k][..., None]).sum(1)
    N /= np.linalg.norm(N, axis=1, keepdims=True)
    t = v[G["tongue"]]
    x = P[:, 0] - t[:, 0].mean()
    back = np.clip((np.percentile(t[:, 2], 99) - P[:, 2]) / np.ptp(t[:, 2]), 0, 1)
    sm = lambda a: np.clip(a, 0, 1) ** 2 * (3 - 2 * np.clip(a, 0, 1))
    r = np.random.default_rng(5)
    g = lambda sg: (lambda z: z / z.std())(cv2.GaussianBlur(r.normal(size=(R, R)).astype("f4"), (0, 0), sg))[k]
    fine, wide = g(1.6), g(22)
    top = sm((N[:, 1] - 0.1) / 0.5)
    c = np.array([0.46, 0.150, 0.145]) * (1 - top[:, None]) + np.array([0.56, 0.265, 0.245]) * top[:, None]
    c = (
        c
        * (1 - 0.20 * np.exp(-((x / 0.0009) ** 2)) * top)[:, None]
        * (1 + (0.07 * top + 0.02) * fine + 0.04 * wide)[:, None]
        * (1 - 0.25 * back - 0.55 * sm((back - 0.45) / 0.5))[:, None]
    )
    a = np.zeros((R, R, 3), "f4")
    a[k] = c
    m = k.astype("f4")
    for _ in range(4):
        w = cv2.GaussianBlur(m, (0, 0), 3)
        bl = cv2.GaussianBlur(a, (0, 0), 3) / np.maximum(w, 1e-4)[..., None]
        nw = (m == 0) & (w > 0.02)
        a[nw] = bl[nw]
        m[nw] = 1
    a[m == 0] = [0.46, 0.16, 0.15]
    assert np.isfinite(a).all()
    a = a.clip(0, 1)
    a = np.where(a <= 0.0031308, a * 12.92, 1.055 * np.maximum(a, 1e-6) ** (1 / 2.4) - 0.055)
    Image.fromarray((a * 255).round().astype("u1")).save(path)
    return f, np.stack((u[..., 0], 1 - u[..., 1]), -1)
