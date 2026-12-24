"""Which triangle of the character every texel of its picture belongs to."""

import numpy as np

from .raster import raster

STEP = 0.4  # texels between the places looked at along the border of a patch


class Texels:
    """The picture holds the surface as patches with narrow gaps between them. A renderer mixes neighbouring texels, so at the border of a patch it also
    reads the gap. A texel in the gap belongs to the border that is nearest; without it the border keeps its old colour, and paint of another patch
    would show there as a speck.

    corners: (N, 3, 2) in texels, without_room: (N) triangles that own nothing"""

    def __init__(self, corners, without_room, width, height):
        pt = np.where(without_room[:, None, None], -9.0, corners) - 0.5  # the middle of a texel is a whole number
        face, share = raster(pt, np.zeros(pt.shape[:2]), width, height)
        self.face, self.share = face.reshape(-1).astype("i4"), np.clip(share.reshape(-1, 3), 0, 1).astype("f4")
        self.width = width
        self._gaps(pt, np.flatnonzero(~without_room), height)

    def _gaps(self, pt, faces, height):
        spot = np.round(pt[faces] * 1000).astype("i8")
        spot = spot[..., 0] * (1 << 31) + spot[..., 1]
        a, b = spot.ravel(), np.roll(spot, -1, 1).ravel()
        order = np.lexsort((np.maximum(a, b), np.minimum(a, b)))
        ends = np.stack((np.minimum(a, b), np.maximum(a, b)), 1)[order]
        same = np.r_[False, (ends[1:] == ends[:-1]).all(1)]
        alone = order[~(same | np.r_[same[1:], False])]  # the edges of one triangle only
        f, k = faces[alone // 3], alone % 3
        p, q = pt[f, k], pt[f, (k + 1) % 3]
        count = np.ceil(np.linalg.norm(q - p, axis=1) / STEP).astype(int) + 1
        best, owner, place = np.full(len(self.face), np.inf), np.zeros(len(self.face), int), np.zeros(len(self.face))
        for first in np.array_split(np.arange(len(f)), count.sum() // 1000000 + 1):
            e = np.repeat(first, count[first])
            t = (np.arange(len(e)) - np.repeat(np.cumsum(count[first]) - count[first], count[first])) / np.maximum(count[e] - 1, 1)
            at = p[e] * (1 - t[:, None]) + q[e] * t[:, None]
            low = np.floor(at)
            for corner in ((0, 0), (1, 0), (0, 1), (1, 1)):
                x, y = (low + corner).astype(int).T
                n = np.flatnonzero((x >= 0) & (x < self.width) & (y >= 0) & (y < height))
                texel = y[n] * self.width + x[n]
                free = self.face[texel] < 0
                n, texel = n[free], texel[free]
                away = np.linalg.norm(low[n] + corner - at[n], axis=1)
                o = np.lexsort((-away, texel))
                o = o[np.r_[texel[o][1:] != texel[o][:-1], True]] if len(o) else o
                o = o[away[o] < best[texel[o]]]
                best[texel[o]], owner[texel[o]], place[texel[o]] = away[o], e[n[o]], t[n[o]]
        won = np.flatnonzero(np.isfinite(best))
        e, t = owner[won], place[won]
        self.face[won] = f[e]
        self.share[won] = 0
        self.share[won, k[e]] = 1 - t
        self.share[won, (k[e] + 1) % 3] = t

    def places(self, meant, portion=2000000):
        """some texels of the triangles that are meant at a time: rows, columns, number of the triangle and share of its corners"""
        found = np.flatnonzero(np.r_[meant, False][self.face])
        for first in range(0, len(found), portion):
            some = found[first : first + portion]
            yield some // self.width, some % self.width, self.face[some], self.share[some]
