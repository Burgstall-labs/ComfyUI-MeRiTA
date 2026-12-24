"""Puts the photographed ear on the ear of the generated head. The two are not in exactly the same place, so the photograph is stretched from one outline to the other."""

import numpy as np
from scipy.spatial import cKDTree

NEAR, FAR = 10.0, 18.0  # mm outside the outline: up to NEAR the skin takes the photograph fully, at FAR not any more
LIGHT = np.array([0.3, 0.59, 0.11])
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


def settle(points, photo, skin, cheek=None):
    """The photograph is lit differently from the finished skin of face and neck. points: finished skin around the ear, photo, skin: its colour there and here
    cheek: the same two colours all over this side of the face. The hue comes from there: right beside the ear a generated beard or hair can wash out the skin
    -> function that gives the factor for every place; it changes slowly from one side of the ear to the other"""
    if len(points) < 100:
        return lambda p: np.ones((len(p), 3))
    change = lambda photo, skin: np.log((skin + 0.02) / (photo + 0.02))
    ratio, tree = change(photo, skin), cKDTree(points)
    if cheek is not None and len(cheek[0]) >= 100:
        hue = np.median(change(*cheek) - change(cheek[0] @ LIGHT, cheek[1] @ LIGHT)[:, None], 0)
        # the brightness of what comes out is that of the skin here
        ratio = hue + np.log((skin @ LIGHT + 0.02) / ((photo * np.exp(hue)) @ LIGHT + 0.02))[:, None]

    def tone(p):
        d, j = tree.query(p, k=min(150, len(points)), workers=8)
        w = 1 / (d + 0.004) ** 2
        return np.exp(np.clip((ratio[j] * w[..., None]).sum(1) / w.sum(1)[:, None], -0.5, 0.35))

    return tone


def beside(points, old, seen, colour):
    """The parts that the camera does not see: the colour of the photographed skin next to them with the old light and shade. seen, colour: points that carry the photograph"""
    d, j = cKDTree(seen).query(points, k=min(12, len(seen)), workers=8)
    w = 1 / (d + 1e-3) ** 2
    near = (colour[j] * w[..., None]).sum(1) / w.sum(1)[:, None]
    light = old.mean(1) / np.maximum(near.mean(1), 0.02)
    return near * np.clip(light, 0.5, 1.05)[:, None]


def clear_of_hair(mm):
    """How far a place in the photograph can be trusted to show the ear. mm: to the nearest hair in it"""
    return sm((mm - 0.3) / 1.0)


def known(outside, ear):
    """How surely a place belongs to the ear (1) or to the skin next to it, which keeps its own colours further off (0)"""
    return np.maximum(ear, 1 - sm((outside - NEAR) / (FAR - NEAR)))
