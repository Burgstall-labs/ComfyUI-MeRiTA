import importlib

import numpy as np


def test_the_skin_between_the_side_pictures_takes_their_tone(merita):
    """the side pictures do not reach the middle of the neck; what the generator painted there must not stay as a light strip"""
    neck = importlib.import_module(f"{merita.__name__}.moving_head.neck")
    x, y = np.meshgrid(np.linspace(-0.05, 0.05, 101), np.linspace(-0.04, 0.04, 81))
    points = np.stack((x.ravel(), y.ravel(), 0 * x.ravel()), 1)
    before = np.tile([0.9, 0.7, 0.6], (len(points), 1))
    photo = np.tile([0.7, 0.5, 0.42], (len(points), 1))
    amount = (np.abs(points[:, 0]) > 0.012) * 1.0
    free = np.ones(len(points))
    free[points[:, 1] > 0.035] = 0  # next to the face the skin already matches it
    shift = neck.carry_tone(points, before, photo, amount, free)
    toned = (before + 0.02) * np.exp(shift) - 0.02
    middle = (np.abs(points[:, 0]) < 0.01) & (points[:, 1] < 0.03)
    assert np.abs(toned[middle] - [0.7, 0.5, 0.42]).max() < 0.02
    assert (shift[free == 0] == 0).all()


def test_no_tone_without_pictures(merita):
    neck = importlib.import_module(f"{merita.__name__}.moving_head.neck")
    points = np.random.default_rng(0).random((200, 3)) * 0.1
    colours = np.full((200, 3), 0.5)
    assert (neck.carry_tone(points, colours, colours * 0.5, np.zeros(200), np.ones(200)) == 0).all()


def test_skin_that_already_has_the_tone_of_the_painted_skin_keeps_it(merita):
    """A shadow that the portraits lighten must not burn out the light skin next to it"""
    neck = importlib.import_module(f"{merita.__name__}.moving_head.neck")
    x = np.linspace(0, 0.06, 1200)
    points = np.stack((x, np.random.default_rng(0).uniform(0, 0.01, 1200), np.zeros(1200)), 1)
    shadow = x < 0.03
    before = np.where(shadow, 0.35, 0.7)[:, None] * np.ones(3)
    photo = np.full((1200, 3), 0.7)
    shift = neck.carry_tone(points, before, photo, shadow * 1.0, np.ones(1200))
    after = (before + 0.02) * np.exp(shift) - 0.02
    assert np.abs(after[x > 0.034] - 0.7).max() < 0.03


def test_the_limit_on_lightening_leaves_the_hue_and_darkening_alone(merita):
    neck = importlib.import_module(f"{merita.__name__}.moving_head.neck")
    x = np.linspace(0, 0.06, 1200)
    points = np.stack((x, np.random.default_rng(0).uniform(0, 0.01, 1200), np.zeros(1200)), 1)
    painted = x < 0.03
    # yellowish generated skin: the portraits make it a little darker and pinker; the unpainted strip has less red than the painted skin will have
    before = np.where(painted[:, None], [0.80, 0.62, 0.45], [0.70, 0.60, 0.42])
    photo = np.tile([0.74, 0.55, 0.47], (1200, 1))
    shift = neck.carry_tone(points, before, photo, painted * 1.0, np.ones(1200))
    step = np.log(np.array([0.74, 0.55, 0.47]) + 0.02) - np.log(np.array([0.80, 0.62, 0.45]) + 0.02)
    assert np.abs(shift[(x > 0.034) & (x < 0.045)] - step).max() < 0.02
