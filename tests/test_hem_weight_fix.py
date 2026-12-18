import numpy as np

from mhr_binding.hem_weight_fix import _hem_height


def _waist(hem):
    angle, y = np.meshgrid(np.linspace(-np.pi, np.pi, 180, endpoint=False), np.arange(-.15, .12, .002))
    rel = np.stack([.15 * np.sin(angle).ravel(), y.ravel(), .15 * np.cos(angle).ravel()], 1)
    return rel, rel[:, 1] > hem(angle.ravel())


def test_colour_boundary_follows_a_tilted_hem():
    rel, shirt = _waist(lambda a: -.04 + .02 * np.cos(a))  # lower at the front, as on maroon
    rgb = np.where(shirt[:, None], [.55, .1, .15], [.75, .65, .5])
    hem = _hem_height(rel, rgb)
    centre = np.radians(np.arange(36) * 10 - 175)
    np.testing.assert_allclose(hem, -.04 + .02 * np.cos(centre), atol=.008)


def test_same_coloured_garments_are_left_alone():
    rel, _ = _waist(lambda a: np.full_like(a, -.04))
    assert np.isnan(_hem_height(rel, np.full((len(rel), 3), .4))).all()
