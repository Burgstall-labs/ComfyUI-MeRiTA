"""The gum line of the teeth."""
import importlib

import numpy as np


def test_no_upper_tooth_is_longer_than_the_central_ones(merita):
    gumline = importlib.import_module(f"{merita.__name__}.moving_head.gumline")
    tooth = lambda x, crown: dict(c=np.array([x, 0, 0]), tip=0.010, co=[np.array([0.010 + crown, 0, 0.001]), np.array([0.011 + crown, 0, 0.002])])
    teeth = [tooth(x, c) for x, c in ((-0.018, 0.0105), (-0.011, 0.0075), (-0.004, 0.008), (0.004, 0.009), (0.011, 0.007), (0.018, 0.008))]
    gumline.even(teeth, 1)
    assert np.allclose([t["co"][0][0] - t["tip"] for t in teeth], [0.0085, 0.0075, 0.008, 0.0085, 0.007, 0.008])
    assert np.allclose(teeth[0]["co"][1], [0.0195, 0, 0.002])
