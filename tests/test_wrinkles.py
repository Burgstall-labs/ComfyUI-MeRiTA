"""The fold of the cheek runs from the wing of the nose past the corner of the mouth."""
import importlib

import numpy as np
import pytest


@pytest.mark.parametrize("side", [1, -1])
def test_the_fold_of_the_cheek_runs_from_the_nose_past_the_corner_of_the_mouth(merita, side):
    """template mm from the point between the irises. In five characters the head model shortens the skin most along this line in a shout:
    22 mm from the middle beside the nose, 25 at the nostrils, 30 above the corner of the mouth (that is at 24 mm, 72 mm down)"""
    wrinkles = importlib.import_module(f"{merita.__name__}.moving_head.wrinkles")
    name, points, wave, across, strength = wrinkles.cheek_fold(side)
    x, y = points[:, 0] * side, points[:, 1]
    assert name.startswith("cheek") and (np.diff(x) > 0).all() and (np.diff(y) < 0).all()
    for at, middle in ((-46, 23.2), (-52, 25), (-58, 27.8), (-64, 29.3)):
        assert abs(np.interp(-at, -y, x) - middle) < 1.2
    assert y.max() < -38 and y.min() < -72 and np.interp(72, -y, x) > 24 + 5  # it never runs into the lips
    along = np.diff(points, axis=0)
    along /= np.linalg.norm(along, axis=1)[:, None]
    assert np.abs(along @ across[:2]).max() < 0.25 and abs(np.linalg.norm(across) - 1) < 1e-6 and across[2] == 0
    assert strength[0] < 0.02 and strength[-1] < 0.02 and 0.8 < strength.max() < 1.3  # it begins and ends softly
    assert strength[np.abs(y + 55) < 6].min() > 0.6  # and is deepest beside the nostrils
    assert 8 <= wave <= 14
