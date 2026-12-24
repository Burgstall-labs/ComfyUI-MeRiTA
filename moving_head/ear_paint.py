"""Puts the photographed ear on the ear of the generated head. The two are not in exactly the same place, so the photograph is stretched from one outline to the other."""

import numpy as np
from scipy.spatial import cKDTree

NEAR, FAR = 10.0, 18.0  # mm outside the outline: up to NEAR the skin takes the photograph fully, at FAR not any more
sm = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))


def stretch(model, photo):
    """(N, 2) outlines with matching points -> function that says for pixels on the model where to look in the photograph; outside: mm outside the outline"""
    centre = model.mean(0)
    flat = lambda q: np.c_[q - centre, np.ones(len(q))]
    affine = np.linalg.lstsq(flat(model), photo, rcond=None)[0]
    rest = photo - flat(model) @ affine
    tree = cKDTree(model)
    size = np.linalg.norm(np.ptp(model, axis=0))

    def look(q, outside):
        d, j = tree.query(q, k=min(24, len(model)), workers=8)
        w = 1 / (d + 0.01 * size) ** 2
        there = flat(q) @ affine + (rest[j] * w[..., None]).sum(1) / w.sum(1)[:, None]
        return q + (there - q) * (1 - sm(np.maximum(outside, 0) / FAR))[:, None]

    return look


def share(outside, facing, shows):
    """How much of the photograph a place takes. outside: mm outside the outline of the ear; facing: 1 towards the camera, 0 sideways; shows: whether the camera sees it"""
    return (1 - sm((outside - NEAR) / (FAR - NEAR))) * sm((facing - 0.05) / 0.3) * shows


def gain(photo, old, weight):
    """One factor per colour that takes the generated ear to the tone of the photographed one, for the parts that the camera does not see"""
    k = weight > 0.7
    return np.clip(np.median(photo[k], 0) / np.maximum(np.median(old[k], 0), 0.02), 0.7, 1.3) if k.sum() > 50 else np.ones(3)
