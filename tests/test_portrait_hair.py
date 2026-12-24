"""Hair in the portraits is not always darker than the skin."""
import importlib

import numpy as np
import pytest


def part(merita):
    return importlib.import_module(f"{merita.__name__}.moving_head.portrait_hair")


def portrait(hair, skin, spread):
    """a face (a disc) with hair above and beside it on a white ground"""
    r = np.random.default_rng(0)
    y, x = np.mgrid[:256, :256]
    head, face = np.hypot(x - 128, (y - 128) * 0.85) < 90, np.hypot(x - 128, (y - 150) * 0.85) < 66
    picture = np.ones((256, 256, 3)) * 0.98
    picture[head] = np.clip(np.array(hair) * (1 + r.normal(0, spread, (head.sum(), 1))), 0, 1)
    picture[face] = np.clip(np.array(skin) + r.normal(0, 0.02, (face.sum(), 3)), 0, 1)
    return picture.astype("f4"), head & ~face, face


@pytest.mark.parametrize(
    "hair, skin",
    [([0.5, 0.5, 0.52], [0.5, 0.33, 0.24]), ([0.85, 0.72, 0.5], [0.85, 0.65, 0.55]), ([0.15, 0.1, 0.08], [0.85, 0.65, 0.55]), ([0.08, 0.07, 0.07], [0.25, 0.16, 0.12])],
    ids=["grey on brown", "blond on light", "dark on light", "black on dark"],
)
def test_hair_is_told_from_skin_by_its_own_colour(merita, hair, skin):
    picture, is_hair, face = portrait(hair, skin, 0.12)
    found = part(merita).hair_like(picture, is_hair & (np.mgrid[:256, :256][0] < 90), face)
    assert found[is_hair].mean() > 0.8 and found[face].mean() < 0.03


def test_dark_hair_on_light_skin_goes_by_brightness_as_before(merita):
    picture, is_hair, face = portrait([0.15, 0.1, 0.08], [0.85, 0.65, 0.55], 0.1)
    light = picture @ np.array([0.3, 0.59, 0.11], "f4")
    assert (part(merita).hair_like(picture, is_hair, face) == ((light < 0.62 * np.median(light[face])) | (light > 0.96))).all()


def test_the_brightness_of_skin_is_measured_and_not_assumed(merita):
    """a bound for shadows in the photographs, as a share of what this skin is like"""
    enough = part(merita).bright_enough
    light, dark = np.full((100, 3), 0.68), np.full((100, 3), 0.15)
    assert enough(light, 1.2).all() and enough(dark, 1.2).all()
    shaded = np.r_[light, light[:20] * 0.4]
    assert not enough(shaded, 1.2)[100:].any()
