"""Software rasterizer and texture lookup."""

import numpy as np

CELLS = 2000000  # so many pixels of boxes are worked on at a time


def raster(tri, z, W, H):
    """tri Nx3x2 pixels, z Nx3 (bigger is closer) -> face number per pixel (-1 empty) and its barycentric weights"""
    a = (tri[:, 1, 0] - tri[:, 0, 0]) * (tri[:, 2, 1] - tri[:, 0, 1]) - (tri[:, 1, 1] - tri[:, 0, 1]) * (tri[:, 2, 0] - tri[:, 0, 0])
    lo = np.maximum(np.ceil(tri.min(1)), 0).astype(int)
    hi = np.minimum(np.floor(tri.max(1)), [W - 1, H - 1]).astype(int)
    k = np.flatnonzero((np.abs(a) > 1e-12) & (hi >= lo).all(1))
    n = (hi - lo + 1)[k].max(1)
    fid = np.full(W * H, -1)
    bar = np.zeros((W * H, 3))
    depth = np.full(W * H, -np.inf)
    for lo_n, hi_n in ((0, 2), (2, 4), (4, 8), (8, 16), (16, 32), (32, 64), (64, 128), (128, np.inf)):
        some = k[(n > lo_n) & (n <= hi_n)]
        if not len(some):
            continue
        most = int(min(hi_n, n.max()))
        for ks in np.array_split(some, np.clip(len(some) * most**2 // CELLS, 1, len(some))):
            wide, high = (hi - lo + 1)[ks].max(0)
            rows = max(1, CELLS // (len(ks) * wide))
            for first in range(0, high, rows):  # a box as large as the picture goes in strips
                gx, gy = [g.ravel() for g in np.meshgrid(np.arange(wide), np.arange(first, min(first + rows, high)))]
                x = lo[ks, 0:1] + gx
                y = lo[ks, 1:2] + gy
                t = tri[ks]
                b0 = ((t[:, 1, 0:1] - x) * (t[:, 2, 1:2] - y) - (t[:, 1, 1:2] - y) * (t[:, 2, 0:1] - x)) / a[ks, None]
                b1 = ((t[:, 2, 0:1] - x) * (t[:, 0, 1:2] - y) - (t[:, 2, 1:2] - y) * (t[:, 0, 0:1] - x)) / a[ks, None]
                r, c = np.nonzero((b0 >= -1e-6) & (b1 >= -1e-6) & (1 - b0 - b1 >= -1e-6) & (x <= hi[ks, 0:1]) & (y <= hi[ks, 1:2]))
                bb = np.stack((b0[r, c], b1[r, c], 1 - b0[r, c] - b1[r, c]), -1)
                at, who = y[r, c] * W + x[r, c], ks[r]
                d = (bb * z[who]).sum(1)
                # the nearest of this portion, then against what is there already
                o = np.lexsort((d, at))
                o = o[np.r_[at[o][1:] != at[o][:-1], True]] if len(o) else o
                o = o[d[o] >= depth[at[o]]]
                depth[at[o]], fid[at[o]], bar[at[o]] = d[o], who[o], bb[o]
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


def out_of_sight(points, z, corners, depth, triangles, slack, size=1024):
    """Which points a surface hides in a picture. points: (N, 2) pixels with their depth z (bigger is closer); corners, depth, triangles: the surface; slack: how much closer it has to be"""
    if not len(triangles):
        return np.zeros(len(points), bool)
    face, share = raster(corners[triangles], depth[triangles], size, size)
    on = face >= 0
    front = np.full(face.shape, -np.inf)
    front[on] = (depth[triangles[face[on]]] * share[on]).sum(1)
    q = np.round(points).astype(int)
    inside = ((q >= 0) & (q < size)).all(1)
    q = np.clip(q, 0, size - 1)
    return inside & (z < front[q[:, 1], q[:, 0]] - slack)
