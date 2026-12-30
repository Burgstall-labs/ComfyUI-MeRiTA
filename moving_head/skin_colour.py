"""Which parts of a picture are skin, and its colour."""
import numpy as np
from scipy import ndimage

gaussian = ndimage.gaussian_filter


def step(low, high, x):
    t = np.clip((x - low) / (high - low), 0, 1)
    return t * t * (3 - 2 * t)


def height(outline):
    return int(np.ptp(np.flatnonzero(outline.any(1))))


def skin_tone(front, outline):
    """The colour of the lit cheeks and the nose in the front view"""
    tall, top = height(outline), np.flatnonzero(outline.any(1))[0]
    middle = int(np.flatnonzero(outline.any(0)).mean())
    box = front[top + int(.45 * tall):top + int(.62 * tall), middle - int(.14 * tall):middle + int(.14 * tall)].reshape(-1, 3)
    light = box.mean(1)
    return np.median(box[light >= np.quantile(light, .35)], 0)


def _ratio(image, tone):
    return np.log(image + .02) - np.log(tone + .02)


def skin(image, tone, tall, dark=1.1, tint=.25):
    """How much each place looks like skin, 0..1. dark, tint: how far (log) the brightness and the colour may be from the tone"""
    ratio = _ratio(np.stack([gaussian(image[..., c], .004 * tall) for c in range(3)], 2), tone)
    light = ratio.mean(2)
    colour = np.abs(ratio - light[..., None]).max(2)
    return step(-dark, -.7 * dark, light) * (1 - step(.5, .8, light)) * (1 - step(tint, 1.8 * tint, colour))
