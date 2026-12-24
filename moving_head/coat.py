"""One coat of paint on the texture of the character."""

import numpy as np

from .raster import raster

WIDER = 1.2  # texels: so much larger the triangles are drawn, so that no gap stays between them and the rim around them has their colour


def owners(corners, width, height):
    """(height, width) number of the triangle that lies on each texel, -1 on the empty ones. corners: (N, 3, 2) in texels"""
    pt = corners - 0.5
    return raster(pt, np.zeros(pt.shape[:2]), width, height)[0]


class Coat:
    """Every texel is mixed once with what was there before the coat: triangles overlap where parts meet, and a tone laid twice makes a dark line there.
    Where they overlap the thicker paint counts. Nothing runs onto the triangles that are not meant."""

    def __init__(self, texture, owner, meant):
        self.texture, self.owner, self.meant = texture, owner, meant
        self.before, self.thick = texture.copy(), np.zeros(texture.shape[:2], "f4")

    def places(self, corners, portion=20000):
        """for some triangles at a time: rows and columns of their texels, the number of the triangle and the share of its corners"""
        height, width = self.owner.shape
        for first in range(0, len(corners), portion):
            pt = corners[first : first + portion] - 0.5
            middle = pt.mean(1, keepdims=True)
            pt = middle + (pt - middle) * (1 + WIDER / np.maximum(np.linalg.norm(pt - middle, axis=2, keepdims=True), 0.5))
            face, share = raster(pt, np.zeros(pt.shape[:2]), width, height)
            y, x = np.nonzero(face >= 0)
            mine = self.owner[y, x]
            k = (mine < 0) | self.meant[mine]
            y, x = y[k], x[k]
            share = np.clip(share[y, x], 0, 1)
            yield y, x, first + face[y, x], share / share.sum(1, keepdims=True)

    def lay(self, y, x, colour, amount):
        k = np.flatnonzero(amount[:, 0] > self.thick[y, x])
        y, x, amount = y[k], x[k], amount[k]
        self.thick[y, x] = amount[:, 0]
        self.texture[y, x] = self.before[y, x] * (1 - amount) + colour[k] * amount
