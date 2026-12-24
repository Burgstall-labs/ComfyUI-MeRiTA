"""Tells hair from skin in a portrait by what the two look like in it: hair can be grey, white or blond, and skin can be darker than hair."""

import numpy as np

from .neck import code, distance

DARK, WHITE = 0.62, 0.96  # hair is darker than this share of the skin; brighter than white is background


def hair_like(picture, sample, skin):
    """pixels that can be hair. picture: (H, W, 3) 0 ... 1; sample: pixels that show hair for certain, above the face; skin: pixels of the bare face"""
    light = picture @ np.array([0.3, 0.59, 0.11], "f4")
    ground = light > WHITE
    dark = (light < DARK * np.median(light[skin])) | ground
    sample = sample & ~ground
    if min(sample.sum(), skin.sum()) < 200 or dark[sample].mean() > 0.7:
        return dark
    r = np.random.default_rng(0)
    pick = lambda m: code(picture[m][r.permutation(m.sum())[:4000]])
    c = code(picture.reshape(-1, 3))
    return (distance(pick(sample), c) < distance(pick(skin), c)).reshape(light.shape) | ground


def bright_enough(colour, usual):
    """which colours (N, 3) are lit skin and no shadow. usual: least sum of the three channels for light skin; darker skin gets its own bound"""
    total = colour.sum(1)
    lit = total[total > 0.1]
    return total > (min(usual, 0.6 * np.median(lit)) if len(lit) else usual)
