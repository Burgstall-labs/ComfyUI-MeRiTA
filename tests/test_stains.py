"""hair that is only painted on the garment"""

import importlib

import numpy as np


def part(merita):
    return importlib.import_module(f"{merita.__name__}.moving_head.stains")


HAIR, CLOTH, SKIN = np.array([0.12, 0.09, 0.07]), np.array([0.9, 0.88, 0.82]), np.array([0.8, 0.6, 0.5])


def samples(colour, n=400):
    return np.clip(colour + np.random.default_rng(0).normal(0, 0.01, (n, 3)), 0, 1)


def figure():
    """a head with hair and a braid down one side, and a shirt with a dark print; 1 pixel is 2.5 mm"""
    x = np.ones((240, 200, 3))
    x[60:200, 40:160] = CLOTH
    x[20:60, 80:120] = SKIN
    x[10:30, 78:122] = HAIR
    x[30:110, 118:126] = HAIR  # the braid
    x[140:160, 80:110] = HAIR  # the print
    head = np.zeros((240, 200), bool)
    head[10:30, 78:122] = True
    return x, (x == 1).all(2), head


def test_a_braid_hangs_together_with_the_hair_and_a_print_does_not(merita):
    x, blank, head = figure()
    hanging, prints = part(merita).dark_places(x, blank, head, samples(HAIR), samples(CLOTH))
    assert hanging[40:108, 120:124].all() and prints[142:158, 82:108].all()
    assert not hanging[142:158, 82:108].any() and not prints[40:108, 120:124].any() and not (hanging | prints)[70:130, 45:75].any()


def test_painted_hair_on_the_garment_is_found_and_the_print_stays(merita):
    module = part(merita)
    x, blank, head = figure()
    prints = module.dark_places(x, blank, head, samples(HAIR), samples(CLOTH))[1]
    u, v = (a.ravel().astype(float) for a in np.meshgrid(np.arange(40, 160), np.arange(60, 200)))
    points, xy = np.c_[u / 400, -v / 400, 0 * u], np.c_[u, v]
    colours = np.tile(CLOTH, (len(u), 1))
    braid, blot, print_ = (abs(u - 122) < 4) & (v < 110), (abs(u - 55) < 5) & (abs(v - 90) < 5), (u >= 80) & (u < 110) & (v >= 140) & (v < 160)
    colours[braid | blot | print_] = HAIR
    cloth = np.ones(len(u), bool)
    out = np.tile([0.0, 0.0, 1.0], (len(u), 1))
    stain, clean, _ = module.painted_hair(points, out, colours, cloth, points[:1] + 9, samples(HAIR), samples(CLOTH), samples(SKIN), [(xy, cloth, prints, 400.0)])
    assert stain[braid | blot].all() and not stain[~(braid | blot)].any()
    amount, fill = module.cover(points, colours, clean, stain)
    assert (amount[stain] == 1).all() and (amount[print_] == 0).all() and np.allclose(fill[stain], CLOTH, atol=0.01)
    mixed = colours * (1 - amount[:, None]) + fill * amount[:, None]
    assert np.allclose(mixed[~print_], CLOTH, atol=0.01) and np.allclose(mixed[print_], HAIR)


def test_a_real_braid_stays_and_its_picture_on_the_shirt_goes_with_its_soft_edge(merita):
    x, y = (a.ravel() for a in np.meshgrid(np.arange(-0.1, 0.1, 0.002), np.arange(-0.1, 0.1, 0.002)))
    bend = 1 / 0.15  # the back is round
    points, out = np.c_[x, y, -(x**2) * bend / 2], np.c_[x * bend, 0 * x, 1 + 0 * x]
    turn = np.linspace(-np.pi, np.pi, 40)
    a, b = (k.ravel() for k in np.meshgrid(turn, np.arange(-0.1, 0.1, 0.002)))
    braid = np.c_[0.013 * np.sin(a), b, 0.013 + 0.013 * np.cos(a)]
    blot, edge = abs(x - 0.06) < 0.012, abs(abs(x - 0.06) - 0.014) < 0.003
    colours = np.where(blot[:, None], HAIR, np.where(edge[:, None], (HAIR + CLOTH) / 2, CLOTH))
    points, out, colours = np.r_[points, braid], np.r_[out, np.c_[np.sin(a), 0 * a, np.cos(a)]], np.r_[colours, np.tile(HAIR, (len(a), 1))]
    out /= np.linalg.norm(out, axis=1)[:, None]
    stain, clean, real = part(merita).painted_hair(points, out, colours, np.ones(len(points), bool), np.array([[0, 0.1, 0.03]]), samples(HAIR), samples(CLOTH), samples(SKIN), [])
    n = len(x)
    assert stain[:n][blot | edge].mean() > 0.98 and not stain[:n][~(blot | edge)].any() and not stain[n:].any()
    assert clean[:n][~(blot | edge)].all() and not clean[n:].any() and real[n:].mean() > 0.95 and not real[:n].any()
    # a round fold of the sleeve with the colour of the hair hangs from nothing
    stain = part(merita).painted_hair(points, out, colours, np.ones(len(points), bool), np.array([[0, 0.5, 0.0]]), samples(HAIR), samples(CLOTH), samples(SKIN), [])[0]
    assert stain[n:].all()


def test_nothing_happens_without_a_stain(merita):
    points = np.random.default_rng(1).uniform(0, 0.2, (300, 3))
    colours = np.tile(CLOTH, (300, 1))
    module = part(merita)
    assert not module.painted_hair(points, points * 0 + [0, 0, 1], colours, np.ones(300, bool), points[:1], samples(HAIR), samples(CLOTH), samples(SKIN), [])[0].any()
    assert not module.cover(points, colours, np.ones(300, bool), np.zeros(300, bool))[0].any()


def test_a_point_below_the_picture_does_not_take_what_its_lower_border_shows(merita):
    """a braid that reached the lower border made the shirt below the picture hair, and it was painted black"""
    portrait_hair = importlib.import_module(f"{merita.__name__}.moving_head.portrait_hair")
    xy = np.array([[10.0, 10.0], [1023.4, 1023.4], [500.0, 1040.0], [-3.0, 500.0], [500.0, -1.0]])
    assert portrait_hair.in_picture(xy, 1024).tolist() == [True, True, False, False, False]


def test_the_colours_of_a_garment_are_known_without_its_stains(merita):
    x = np.concatenate([samples(CLOTH, 900), samples(np.array([0.3, 0.5, 0.4]), 900), samples((HAIR + CLOTH) / 2, 20)])
    kept = part(merita).common(x)
    near = lambda c: (np.abs(kept - c).max(1) < 0.06).sum()
    assert near(CLOTH) > 800 and near(np.array([0.3, 0.5, 0.4])) > 800 and near((HAIR + CLOTH) / 2) == 0


def test_the_ends_of_the_hair_take_the_tone_of_the_portraits(merita):
    points = np.c_[np.zeros(200), np.linspace(0, 0.2, 200), np.zeros(200)]
    colours, real = samples(np.array([0.7, 0.5, 0.2]), 200), points[:, 1] < 0.1
    share, change = part(merita).tone_of_the_ends(real, colours, points, samples(np.array([0.7, 0.6, 0.5])), 1.0)
    toned = (colours + 0.02) * np.exp(share[:, None] * change) - 0.02
    assert np.allclose(toned[real].mean(0), [0.7, 0.6, 0.5], atol=0.02) and np.allclose(toned[points[:, 1] > 0.11], colours[points[:, 1] > 0.11])


def test_the_tint_of_the_hair_beside_it_is_a_stain_and_a_shadow_is_not(merita):
    x, y = (a.ravel() for a in np.meshgrid(np.arange(0, 0.15, 0.003), np.arange(0, 0.1, 0.003)))
    points, real = np.c_[x, y, 0 * x], x < 0.006
    green, blond = np.array([0.55, 0.75, 0.58]), np.array([0.75, 0.6, 0.3])
    olive, shade = (x > 0.01) & (x < 0.03) & (y < 0.05), (x > 0.01) & (x < 0.03) & (y > 0.06)
    colours = np.where(real[:, None], blond, np.where(olive[:, None], 0.7 * green + 0.3 * blond, np.where(shade[:, None], 0.85 * green, green)))
    found = part(merita).tinted(points, colours, ~real, real, samples(blond))
    assert found[olive].all() and not found[~olive].any()


def test_a_white_shirt_that_no_picture_tells_from_the_background_is_no_hair(merita):
    """its points took the label of the nearest ones that a picture shows, a braid, and were cut out of the back; the side of the braid that lies on the back
    has the colour of the shirt too and stays, or the braid gets a hole"""
    x = np.arange(0, 0.2, 0.002)
    points = np.c_[x, 0 * x, 0 * x]
    labelled, seen = np.ones(len(x), bool), (x < 0.02) | (x > 0.18)
    colours = np.where((x < 0.012)[:, None], HAIR, CLOTH)
    module, chest = part(merita), np.concatenate([samples(CLOTH), samples(CLOTH * 0.8)])
    found = module.surely_garment(points, colours, seen, labelled, labelled, samples(HAIR), chest)
    assert np.array_equal(found, (x > 0.0405) & ~seen)
    assert not module.surely_garment(points, colours, seen, labelled, ~labelled, samples(HAIR), chest).any()
    assert not module.surely_garment(points, colours, seen, labelled, labelled, samples(HAIR), chest[:0]).any()


def test_a_spot_of_another_colour_left_in_a_stain_goes_and_the_skin_at_the_collar_stays(merita):
    """single points between hair and garment, or in the colour of skin, stayed as spots on the shoulder"""
    x, y = (a.ravel() for a in np.meshgrid(np.arange(0, 0.2, 0.002), np.arange(0, 0.12, 0.002)))
    points, out = np.c_[x, y, 0 * x], np.tile([0.0, 0.0, 1.0], (len(x), 1))
    cloth, neck = y < 0.105, y > 0.09
    blot, spot, far = (abs(x - 0.1) < 0.012) & (y < 0.07), (abs(x - 0.12) < 0.004) & (abs(y - 0.04) < 0.004), (abs(x - 0.18) < 0.004) & (abs(y - 0.03) < 0.004)
    colours = np.where(blot[:, None], HAIR, np.where((neck | spot | far)[:, None], SKIN, CLOTH))
    stain = part(merita).painted_hair(points, out, colours, cloth, points[:1] + 9, samples(HAIR), samples(CLOTH), samples(SKIN), [])[0]
    assert stain[blot | spot].all() and not stain[neck].any() and not stain[far].any()


def test_single_pixels_at_an_outline_are_no_print(merita):
    x, blank, head = figure()
    x[180, 60] = x[190:192, 90] = HAIR
    prints = part(merita).dark_places(x, blank, head, samples(HAIR), samples(CLOTH), least=25)[1]
    assert not prints[175:195].any() and prints[142:158, 82:108].all()


def test_only_the_ends_that_no_portrait_has_painted_take_its_tone(merita):
    """the upper part of a pony tail is painted from the photographs already; the mean of both made its lower border pink and left the end yellow"""
    y = np.repeat(np.arange(0, 0.3, 0.001), 5)
    points, real = np.c_[np.tile(np.arange(5) * 0.001, 300), y, 0 * y], np.ones(len(y), bool)
    photo, old = np.array([0.8, 0.7, 0.6]), np.array([0.7, 0.55, 0.28])
    colours = np.where((y > 0.1)[:, None], photo, old)
    share, change = part(merita).tone_of_the_ends(real, colours, points, samples(photo), 0.1)
    assert np.allclose((colours + 0.02) * np.exp(share[:, None] * change) - 0.02, photo, atol=0.02)


def test_the_shirt_close_beside_a_braid_is_no_flat_place_of_the_braid(merita):
    x, y = (a.ravel() for a in np.meshgrid(np.arange(-0.1, 0.1, 0.002), np.arange(-0.1, 0.1, 0.002)))
    a, b = (k.ravel() for k in np.meshgrid(np.linspace(-np.pi, np.pi, 40), np.arange(-0.1, 0.1, 0.002)))
    points = np.r_[np.c_[x, y, 0 * x], np.c_[0.013 * np.sin(a), b, 0.013 + 0.013 * np.cos(a)]]
    out = np.r_[np.tile([0.0, 0.0, 1.0], (len(x), 1)), np.c_[np.sin(a), 0 * a, np.cos(a)]]
    blot = (x > 0.017) & (x < 0.024)
    colours = np.r_[np.where(blot[:, None], HAIR, CLOTH), np.tile(HAIR, (len(a), 1))]
    stain, _, real = part(merita).painted_hair(points, out, colours, np.ones(len(points), bool), np.array([[0, 0.1, 0.03]]), samples(HAIR), samples(CLOTH), samples(SKIN), [])
    assert not real[: len(x)][blot].any() and stain[: len(x)][blot].mean() > 0.95 and real[len(x) :].mean() > 0.95


def test_without_hair_that_hangs_on_the_garment_nothing_is_painted(merita, monkeypatch):
    """Navy has short hair under a cap, but trousers in its colour: 9663 points of them were painted like the shirt"""
    module = part(merita)
    n = 2000
    points = np.c_[np.random.default_rng(0).uniform(-0.1, 0.1, n), np.linspace(-0.45, 0.0, n), np.zeros(n)]
    colours, cloth = np.where((points[:, 1] < -0.42)[:, None], HAIR, CLOTH), np.ones(n, bool)
    picture = np.zeros((100, 100, 3), "u1")
    view = {"front": (picture, (0, 0, 100), np.zeros((1024, 1024, 3)), np.ones((1024, 1024), bool), 2000.0, lambda x: x[:, :2] * 0, np.ones(n))}
    monkeypatch.setattr(module, "dark_places", lambda *a, **k: (np.ones((100, 100), bool), np.zeros((100, 100), bool)))
    monkeypatch.setattr(module, "painted_hair", lambda *a, **k: (points[:, 1] < -0.42, points[:, 1] >= -0.42, np.zeros(n, bool)))
    amount, _, share, _, report = module.on_the_garment(points, points * 0 + [0, 0, 1], colours, cloth, points[:5], samples(HAIR), samples(SKIN), view, 0.0, 0.0, np.arange(n) * 1.0, -0.14)
    assert not amount.any() and not share.any() and report == {"painted": 0, "real": 0}


def test_a_hand_beside_the_body_is_never_garment(merita, monkeypatch):
    """in the A-pose of the rig the hands hang as low as the chest; Mint's left hand became green"""
    module, asked = part(merita), []
    n = 4000
    points = np.c_[np.linspace(-0.6, 0.6, n), np.random.default_rng(0).uniform(-0.45, -0.05, n), np.zeros(n)]
    view = {"front": (np.zeros((100, 100, 3), "u1"), (0, 0, 100), np.zeros((1024, 1024, 3)), np.ones((1024, 1024), bool), 2000.0, lambda x: x[:, :2] * 0, np.ones(n))}
    monkeypatch.setattr(module, "dark_places", lambda *a, **k: (np.ones((100, 100), bool), np.zeros((100, 100), bool)))
    monkeypatch.setattr(module, "painted_hair", lambda p, n_, c, cloth, *a, **k: asked.append(cloth) or (np.zeros(n, bool),) * 3)
    module.on_the_garment(points, points * 0 + [0, 0, 1], np.tile(CLOTH, (n, 1)), np.ones(n, bool), points[:5], samples(HAIR), samples(SKIN), view, 0.0, 0.0, np.arange(n) % 7 * 1.0, -0.14)
    assert not asked[0][abs(points[:, 0]) > 0.31].any() and asked[0][abs(points[:, 0]) < 0.29].all()
