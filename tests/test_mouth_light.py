"""The inside of the mouth gets dark towards the throat."""
import importlib

import numpy as np


def luminance(srgb):
    linear = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
    return linear @ [0.2126, 0.7152, 0.0722]


def test_the_wall_of_the_mouth_is_red_at_the_lips_and_dark_in_the_depth(merita):
    """the model ends in a wall some centimetres behind the teeth; a real mouth goes on into the throat, and a light in front of the face does not come back from there"""
    light = importlib.import_module(f"{merita.__name__}.moving_head.mouth_light")
    far = np.array([0.0, 0.004, 0.012, 0.02, 0.03, 0.045, 0.07])
    colour = light.wall_colour(far)
    assert colour.shape == (7, 3) and np.allclose(colour[0], light.WALL) and np.allclose(colour[1], light.WALL)
    bright = luminance(colour)
    assert (np.diff(bright) <= 0).all()
    assert bright[-1] < 0.12 * bright[0] and bright[-2] < 0.12 * bright[0]  # behind the teeth it is nearly black
    assert bright[2] > 0.5 * bright[0]  # the inside of the lips and the gums before the teeth stay as they were
    assert (colour[:, 0] > colour[:, 1]).all() and (colour[:, 0] > colour[:, 2]).all()  # dark red, not grey
    assert np.allclose(light.inward(far)[[0, 1, -1]], [0, 0, 1])
    assert luminance(light.wall_colour(np.array([0.02])))[0] < 0.3 * bright[0]  # the cheek beside the back teeth lies in their shadow
