"""The photographed ear on the ear of the generated head."""
import importlib

import numpy as np


def part(merita):
    return importlib.import_module(f"{merita.__name__}.moving_head.ear_paint")


def test_the_outline_of_the_model_shows_the_outline_of_the_photograph(merita):
    a = np.linspace(0, 2 * np.pi, 160, endpoint=False)
    model = np.stack((400 + 40 * np.cos(a), 300 + 70 * np.sin(a)), 1)
    photo = np.stack((412 + 44 * np.cos(a) + 3 * np.sin(2 * a), 295 + 80 * np.sin(a)), 1)
    look = part(merita).stretch(model, photo)
    assert np.abs(look(model, np.zeros(160)) - photo).max() < 1.0
    middle = look(np.array([[400.0, 300.0]]), np.array([-20.0]))
    assert np.abs(middle - [412, 295]).max() < 1.0
    away = np.array([[400.0, 420.0]])
    assert np.allclose(look(away, np.array([18.5])), away)  # further off the photograph is where it always was


def test_only_what_the_camera_sees_takes_the_photograph(merita):
    s = part(merita).share(np.array([-5, 8, 14, 19, -5, -5]), np.array([1, 1, 1, 1, 0.0, 1]), np.array([1, 1, 1, 1, 1, 0]))
    assert s[0] == s[1] == 1 and 0.4 < s[2] < 0.6 and s[3] == s[4] == s[5] == 0


def test_the_hidden_side_of_the_ear_gets_the_tone_of_the_photograph(merita):
    old = np.tile([0.8, 0.5, 0.4], (200, 1))
    assert np.allclose(part(merita).gain(old * [0.9, 1.1, 1.0], old, np.ones(200)), [0.9, 1.1, 1.0])
    assert np.allclose(part(merita).gain(old * 3, old, np.zeros(200)), 1)


def test_what_the_side_picture_misses_takes_the_colour_of_the_skin_next_to_it(merita):
    seen = np.stack((np.linspace(0, 0.03, 40), np.zeros(40), np.zeros(40)), 1)
    skin = np.tile([0.8, 0.55, 0.42], (40, 1))
    old = np.array([[0.55, 0.55, 0.56], [0.2, 0.2, 0.2], [0.95, 0.95, 0.95]])  # grey: light, in the shade, a white spot
    out = part(merita).beside(np.array([[0.01, 0.004, 0]] * 3), old, seen, skin)
    assert np.allclose(out / out.sum(1, keepdims=True), [0.8 / 1.77, 0.55 / 1.77, 0.42 / 1.77], atol=0.01)
    light = out.mean(1) / skin[0].mean()
    assert 0.8 < light[0] < 1 and 0.4 < light[1] < 0.6 and light[2] <= 1.05


def test_the_ear_takes_no_colour_from_the_hair_in_the_photograph(merita):
    clear = part(merita).clear_of_hair(np.array([0.0, 0.3, 0.8, 1.5, 9.0]))
    assert clear[0] == clear[1] == 0 and 0.3 < clear[2] < 0.7 and clear[3] == clear[4] == 1


def test_the_skin_beside_the_ear_fades_back_to_what_it_was(merita):
    known = part(merita).known(np.array([-5.0, 5.0, 14.0, 18.0, 5.0]), np.array([0, 0, 0, 0, 1.0]))
    assert known[0] == known[1] == known[4] == 1 and 0.3 < known[2] < 0.7 and known[3] == 0


def test_the_photograph_takes_the_tone_of_the_skin_around_it(merita):
    """the new face before the ear is darker than the photograph, the neck below it only a little: the ear between them has no edge to either"""
    ear = part(merita)
    r = np.random.default_rng(0)
    face = np.c_[r.uniform(0.02, 0.03, 400), r.uniform(-0.03, 0.03, 400), np.zeros(400)]
    neck = np.c_[r.uniform(-0.03, 0.03, 400), r.uniform(-0.05, -0.04, 400), np.zeros(400)]
    around, photo = np.r_[face, neck], r.uniform(0.35, 0.45, (800, 3))
    skin = photo * np.r_[np.full((400, 3), 0.7), np.full((400, 3), 0.95)]
    tone = ear.settle(around, photo, skin)
    at = lambda *p: tone(np.array([p], float))[0]
    assert np.allclose(at(0.021, 0.02, 0), 0.7, atol=0.04) and np.allclose(at(-0.02, -0.041, 0), 0.95, atol=0.04)
    path = tone(np.linspace([0.02, 0, 0], [-0.02, -0.04, 0], 60))
    assert np.abs(np.diff(path, axis=0)).max() < 0.03 and 0.7 < path[30].mean() < 0.95


def test_without_skin_around_the_photograph_stays_as_it_is(merita):
    none = np.zeros((5, 3))
    assert (part(merita).settle(none, none, none)(np.ones((4, 3))) == 1).all()


def test_the_ear_keeps_the_hue_of_the_photograph_where_the_skin_beside_it_is_pale(merita):
    """a generated grey beard reaches the ear and washes out the skin there: that says how bright the ear is, but not which colour skin has"""
    ear = part(merita)
    r = np.random.default_rng(0)
    around = np.c_[r.uniform(0.02, 0.03, 300), r.uniform(-0.03, 0.03, 300), np.zeros(300)]
    photo = np.array([0.84, 0.62, 0.52]) * r.uniform(0.9, 1.1, (300, 1))
    skin = photo * 0.9 * [0.93, 1.02, 1.07]
    cheek = np.array([0.84, 0.62, 0.52]) * r.uniform(0.8, 1.2, (500, 1))
    got = ear.settle(around, photo, skin, (cheek, cheek * 0.95))(around[:50])
    assert np.allclose(got / got.mean(1, keepdims=True), 1, atol=0.01)  # no change of hue
    assert np.allclose((photo[:50] * got) @ ear.LIGHT, skin[:50] @ ear.LIGHT, rtol=0.03)
