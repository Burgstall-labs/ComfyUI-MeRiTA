"""Software rasterizer and texture lookup."""

import numpy as np


def raster(tri, z, W, H):
    """tri Nx3x2 pixels, z Nx3 (bigger is closer) -> face number per pixel (-1 empty) and its barycentric weights"""
    a = (tri[:, 1, 0] - tri[:, 0, 0]) * (tri[:, 2, 1] - tri[:, 0, 1]) - (tri[:, 1, 1] - tri[:, 0, 1]) * (tri[:, 2, 0] - tri[:, 0, 0])
    lo = np.maximum(np.ceil(tri.min(1)), 0).astype(int)
    hi = np.minimum(np.floor(tri.max(1)), [W - 1, H - 1]).astype(int)
    k = np.flatnonzero((np.abs(a) > 1e-12) & (hi >= lo).all(1))
    n = (hi - lo + 1)[k].max(1)
    P = []
    D = []
    I = []
    BB = []
    for lo_n, hi_n in ((0, 2), (2, 4), (4, 8), (8, 16), (16, 32), (32, 64), (64, 128), (128, 2048)):
        for ks in (
            np.array_split(k[(n > lo_n) & (n <= hi_n)], max(1, ((n > lo_n) & (n <= hi_n)).sum() * hi_n**2 // 4000000))
            if hi_n < 2048
            else [k[(n > lo_n)]]
        ):
            if not len(ks):
                continue
            m = (hi - lo + 1)[ks].max()
            gx, gy = [g.ravel() for g in np.meshgrid(np.arange(m), np.arange(m))]
            x = lo[ks, 0:1] + gx
            y = lo[ks, 1:2] + gy
            t = tri[ks]
            b0 = ((t[:, 1, 0:1] - x) * (t[:, 2, 1:2] - y) - (t[:, 1, 1:2] - y) * (t[:, 2, 0:1] - x)) / a[ks, None]
            b1 = ((t[:, 2, 0:1] - x) * (t[:, 0, 1:2] - y) - (t[:, 2, 1:2] - y) * (t[:, 0, 0:1] - x)) / a[ks, None]
            b = np.stack((b0, b1, 1 - b0 - b1), -1)
            ok = (b >= -1e-6).all(-1) & (x <= hi[ks, 0:1]) & (y <= hi[ks, 1:2])
            r, c = np.nonzero(ok)
            bb = b[r, c]
            P.append(y[r, c] * W + x[r, c])
            D.append((bb * z[ks[r]]).sum(1))
            I.append(ks[r])
            BB.append(bb)
    fid = np.full(W * H, -1)
    bar = np.zeros((W * H, 3))
    if P:
        P, D, I, BB = map(np.concatenate, (P, D, I, BB))
        o = np.lexsort((D, P))
        P, I, BB = P[o], I[o], BB[o]
        last = np.r_[P[1:] != P[:-1], True]
        fid[P[last]] = I[last]
        bar[P[last]] = BB[last]
    return fid.reshape(H, W), bar.reshape(H, W, 3)


def tex(im, uv):
    """bilinear texture colour; v runs upwards"""
    h, w = im.shape[:2]
    x = np.clip(uv[..., 0] * w - 0.5, 0, w - 1.001)
    y = np.clip((1 - uv[..., 1]) * h - 0.5, 0, h - 1.001)
    i, j = x.astype(int), y.astype(int)
    fx, fy = (x - i)[..., None], (y - j)[..., None]
    return (im[j, i] * (1 - fx) + im[j, i + 1] * fx) * (1 - fy) + (im[j + 1, i] * (1 - fx) + im[j + 1, i + 1] * fx) * fy


def shade(n, l=(0.25, 0.35, 0.9)):
    l = np.array(l) / np.linalg.norm(l)
    return 0.35 + 0.65 * np.clip(n @ l, 0, 1)
