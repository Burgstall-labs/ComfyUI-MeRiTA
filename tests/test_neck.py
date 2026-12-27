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


def test_a_side_without_skin_to_compare_takes_the_tone_of_the_other_side(merita):
    """long hair can hide the neck from one side picture: without a tone that side stayed lighter than the other"""
    neck = importlib.import_module(f"{merita.__name__}.moving_head.neck")
    rng = np.random.default_rng(0)
    a, y = (g.ravel() for g in np.meshgrid(np.linspace(0, 2 * np.pi, 160, endpoint=False), np.linspace(-0.06, 0.06, 60)))
    points = np.stack((0.05 * np.sin(a), y, 0.05 * np.cos(a)), 1)
    out = np.stack((np.sin(a), 0 * a, np.cos(a)), 1)
    n = len(points)
    noise = lambda c, k=n: np.clip(np.array(c) + rng.normal(0, 0.004, (k, 3)), 0, 1)
    colours, everything = noise((0.5, 0.35, 0.25)), np.ones(n, bool)
    more = np.array([[1.0, 0, 0]] * 600)  # samples of garment and hair far away
    points, out = np.concatenate((points, more, more + 1)), np.concatenate((out, more * 0, more * 0))
    colours = np.concatenate((colours, noise((0.2, 0.3, 0.8), 600), noise((0.05, 0.05, 0.05), 600)))
    which = lambda k: np.repeat(np.arange(3) == k, (n, 600, 600))
    picture = np.broadcast_to(np.array([0.625, 0.4375, 0.3125]), (1024, 1024, 3)).astype("f4")  # lighter than the body
    clear = np.zeros((1024, 1024), bool)
    views = []
    for name, side in (("right", -1), ("left", 1)):
        facing = side * out[:, 0]
        project = lambda X, side=side: np.stack((512 - side * X[:, 2] * 4000, 512 - X[:, 1] * 4000), 1)
        views.append((name, project, facing, which(0) & (facing > 0), picture, clear, clear, 4.0))
    face = points[which(0) & (out[:, 0] > 0.5)]  # only the left side has skin next to the face that can be compared
    hidden = which(0) & (out[:, 0] < 0)
    colours[hidden] = [0.06, 0.05, 0.05]  # the other one is in the colour of the hair
    report = neck.neck_paint(points, colours, which(0), hidden, which(0) & ~hidden, which(1), which(2), face, views, rng, True)[-1]
    assert np.allclose(report["tone_left"], 0.8, atol=0.03)
    assert np.allclose(report["tone_right"], report["tone_left"], atol=0.03)


def test_what_the_new_face_hides_is_not_seen(merita):
    """the side pictures look through the opening that was cut for the face onto the inner wall of the head; the tone of the neck was measured there"""
    raster = importlib.import_module(f"{merita.__name__}.moving_head.raster")
    corners = np.array([[10.0, 10.0], [90.0, 10.0], [90.0, 90.0], [10.0, 90.0]])
    face, depth = np.array([[0, 1, 2], [0, 2, 3]]), np.full(4, 0.5)
    points = np.array([[50.0, 50.0], [50.0, 50.0], [50.0, 50.0], [95.0, 50.0], [500.0, 50.0]])
    hidden = raster.out_of_sight(points, np.array([0.3, 0.498, 0.7, 0.3, 0.3]), corners, depth, face, slack=0.004, size=100)
    assert hidden.tolist() == [True, False, False, False, False]
    assert not raster.out_of_sight(points, np.zeros(5), corners[:0], depth[:0], face[:0], slack=0.004, size=100).any()
