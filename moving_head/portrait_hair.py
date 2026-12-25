"""Tells hair from skin in a portrait by what the two look like in it: hair can be grey, white or blond, and skin can be darker than hair."""

import cv2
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


class NoHair(Exception):
    """there is nothing for the hair step to do"""


def hairy_views(masks, least=2000):
    """names of the views whose mask (1024 x 1024) shows hair"""
    found = [n for n, m in masks.items() if m.sum() > least]
    if not found:
        raise NoHair("The portraits show no hair.")
    return found


def in_picture(xy, size):
    """Which of these pixels a square picture has. What lies outside it is not shown, whatever its border has there"""
    q = np.round(xy)
    return ((q >= 0) & (q < size)).all(1)


def plain_background(picture, white=0.86, near=0.07):
    """(H, W) what looks like the border of the picture and is connected to it. picture: (H, W, 3) of 0 ... 1; the figure may reach the lower border"""
    h = len(picture)
    edge = np.concatenate([picture[: h // 40].reshape(-1, 3), picture[: h // 2, :4].reshape(-1, 3), picture[: h // 2, -4:].reshape(-1, 3)])
    level = np.median(edge, 0)
    like = picture.min(2) > white if level.min() > white + 0.02 else np.abs(picture - level).max(2) < near
    parts = cv2.connectedComponents(like.astype("u1"))[1]
    reached = np.unique(np.r_[parts[0], parts[:, 0], parts[:, -1]])
    return np.isin(parts, reached[reached > 0])
