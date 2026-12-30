"""Portraits without the light of their picture, from base colours that an image model has made of them.

The model takes away shine and shadow and keeps pores, wrinkles and stubble, but it also makes skin lighter: the skin gets the middle colour
of the portrait back. Hair, eyes and the background stay as they are in the portrait."""

import cv2
import numpy as np
from scipy import ndimage
from scipy.spatial.transform import Rotation as Rn

from .raster import raster
from .skin_colour import height, skin, skin_tone

GREY = np.array([0.3, 0.59, 0.11], "f4")
soft = ndimage.gaussian_filter


def camera(fit, k, points):
    """points of the fitted face in portrait k -> their pixels, and their depth (bigger is closer)"""
    p = fit["P"][k]
    at = (points - fit["c0"]) @ Rn.from_rotvec(p[:3]).as_matrix().T
    scale = np.exp(p[3]) / (1 - at[:, 2] / float(fit["D"]))
    return np.stack((at[:, 0] * scale + p[4], -at[:, 1] * scale + p[5]), 1), at[:, 2]


def eyes_in_portraits(fit, groups, faces, size=1024):
    """portrait name -> where the eyeballs show between the lids"""
    faces = faces[(groups["eyes"] | groups["skin_exterior"])[faces].all(1)]
    found = {}
    for k, name in enumerate(fit["names"]):
        pixels, depth = camera(fit, k, fit["v"].astype("f8"))
        face, _ = raster(pixels[faces], depth[faces], size, size)
        found[str(name)] = (face >= 0) & groups["eyes"][faces[face, 0]]
    return found


def _figure(picture):
    outline = ndimage.binary_fill_holes(picture.min(2) < 0.93)
    parts, n = ndimage.label(outline)
    return parts == np.argmax(np.bincount(parts.ravel())[1:]) + 1 if n else outline


def take_out_light(portraits, colours, eyes, hair=None):
    """portraits, colours: view name -> uint8 picture, the front first; eyes, hair: view name -> mask. Without hair masks the hair is tied back: dark hair is then found by its colour.
    -> view name -> uint8 picture"""
    out, front = {}, None
    for name, portrait in portraits.items():
        view = portrait.astype("f4") / 255
        plain = cv2.resize(colours[name], portrait.shape[1::-1], interpolation=cv2.INTER_AREA).astype("f4") / 255
        outline = _figure(view)
        keep = soft(ndimage.binary_dilation(eyes[name], iterations=2).astype("f4"), 1.5) if name in eyes else np.zeros(view.shape[:2], "f4")
        if hair is not None:
            keep = np.maximum(keep, soft(hair[name].astype("f4"), 2))
        # beside the face there can be hair of about the colour of skin: the front view says what skin is
        if not outline.any():
            out[name] = portrait
            continue
        own = skin_tone(view, outline) if front is None else front
        tall = height(outline) * 0.75
        for dark in (1.1, 0.9, 0.9):
            found = skin(view, own, tall, dark, 0.15) * (1 - keep) * outline > 0.5
            if found.sum() < 2000:
                break
            own = np.exp(np.median(np.log(view[found] + 0.02), 0)) - 0.02
        if found.sum() < 2000:  # hardly any skin to compare
            out[name] = portrait
            continue
        front = own if front is None else front
        gain = np.median(np.log(view[found] + 0.02), 0) - np.median(np.log(plain[found] + 0.02), 0)
        plain = np.exp(np.log(plain + 0.02) + gain) - 0.02
        if hair is None:
            darker = np.log((own @ GREY + 0.05) / (view @ GREY + 0.05))
            keep = np.maximum(keep, soft((darker > 1.35).astype("f4"), 1.2))
        gaps = soft(ndimage.binary_dilation(view.min(2) > 0.9, iterations=2).astype("f4"), 1)  # the white background between curls
        share = (1 - keep) * (1 - gaps) * soft(ndimage.binary_erosion(outline).astype("f4"), 0.7)
        view = view + share[..., None] * (plain - view)
        out[name] = (view * 255).round().clip(0, 255).astype("u1")
    return out
