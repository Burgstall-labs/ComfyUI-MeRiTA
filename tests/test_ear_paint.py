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


def test_an_opening_in_the_lobe_shows_skin_and_the_ear_canal_stays_dark(merita):
    skin, canal, dark = np.array([0.8, 0.6, 0.5]), np.array([0.2, 0.1, 0.1]), np.array([0.3, 0.2, 0.2])
    photo = np.stack((skin, canal, skin))
    got = part(merita).behind(photo, outside=np.array([-5.0, -8.0, 4.0]), hair=np.array([20.0, 20.0, 20.0]), dark=dark)
    assert np.allclose(got[0], skin)  # shade would show as a spot in a shallow opening
    assert np.all(got[1] <= canal)
    assert np.allclose(got[2], skin)  # beside the ear lies what the photograph shows there, not a dark spot


def test_hair_over_the_ear_does_not_colour_what_lies_behind_it(merita):
    dark = np.array([0.3, 0.2, 0.2])
    got = part(merita).behind(np.array([[0.05, 0.05, 0.05]]), outside=np.array([-5.0]), hair=np.array([0.0]), dark=dark)
    assert np.allclose(got[0], dark)


def test_a_narrow_opening_in_the_ear_is_closed_level_with_its_edge_and_the_bowl_keeps_its_depth(merita):
    px, mm = 4.0, 100.0  # pixels per mm; mm per unit of height
    y, x = np.mgrid[:240, :240] / px
    outside = np.hypot(x - 30, y - 30) - 28.0
    height = np.where(outside < 0, 0.05, -9.0).astype("f4")
    height[np.hypot(x - 18, y - 30) < 1.5] = -9.0  # an opening of 3 mm
    height[np.hypot(x - 40, y - 30) < 8.0] = 0.05 - 0.08  # a bowl, 16 mm wide and 8 mm deep
    xy, z, quads = part(merita).floor(height, outside, px, mm)
    at = xy[quads].mean(1) / px
    deep = (0.05 - z[quads].mean(1)) * mm
    hole = np.hypot(at[:, 0] - 18, at[:, 1] - 30) < 1.5
    assert hole.sum() >= 4 and np.all((deep[hole] > 0.0) & (deep[hole] < 1.0))
    assert not np.any(np.hypot(at[:, 0] - 40, at[:, 1] - 30) < 3.0)
    assert np.all(np.interp(np.hypot(at[:, 0] - 30, at[:, 1] - 30), [0, 28], [-28, 0]) < -1.0)  # not at the rim of the ear


def test_the_floor_of_an_opening_does_not_climb_what_stands_beside_it(merita):
    """a curl that hangs 20 mm before the ear, next to an opening: the floor would show as a streak of skin across the hair"""
    px, mm = 4.0, 100.0
    y, x = np.mgrid[:240, :240] / px
    outside = np.hypot(x - 30, y - 30) - 28.0
    height = np.where(outside < 0, 0.05, -9.0).astype("f4")
    height[(outside < 0) & (x > 31)] = 0.25
    height[np.hypot(x - 30, y - 30) < 1.5] = -9.0
    xy, z, quads = part(merita).floor(height, outside, px, mm)
    assert len(quads) and np.ptp(z[quads], axis=1).max() * mm <= 3.0


def test_an_ear_without_openings_gets_no_floor(merita):
    y, x = np.mgrid[:240, :240] / 4.0
    outside = np.hypot(x - 30, y - 30) - 28.0
    xy, z, quads = part(merita).floor(np.where(outside < 0, 0.05, -9.0).astype("f4"), outside, 4.0, 100.0)
    assert len(quads) == 0


def test_the_floor_ends_below_the_skin_around_the_opening(merita):
    px, mm = 4.0, 100.0
    y, x = np.mgrid[:240, :240] / px
    outside = np.hypot(x - 30, y - 30) - 28.0
    height = 0.05 - np.clip(6.0 - np.abs(x - 30), 0, None) * 0.003  # a valley with slanting sides
    height = np.where(outside < 0, height, -9.0).astype("f4")
    height[np.hypot(x - 30, y - 30) < 1.0] = -9.0
    xy, z, quads = part(merita).floor(height, outside, px, mm)
    edges = np.sort(np.concatenate([quads[:, [k, (k + 1) % 4]] for k in range(4)]), 1)
    edge, count = np.unique(edges, axis=0, return_counts=True)
    rim = np.unique(edge[count == 1])
    there = height[xy[rim, 1].astype(int), xy[rim, 0].astype(int)]
    assert len(rim) > 8 and np.all((z[rim] < there) | (there < -8))


def test_the_ear_canal_is_left_open(merita):
    y, x = np.mgrid[:240, :240] / 4.0
    outside = np.hypot(x - 30, y - 30) - 28.0
    height = np.where(outside < 0, 0.05, -9.0).astype("f4")
    height[(np.abs(x - 30) < 3) & (np.abs(y - 30) < 6)] = -9.0
    assert len(part(merita).floor(height, outside, 4.0, 100.0)[2]) == 0


def test_the_photograph_of_the_ear_fades_out_towards_the_new_face(merita):
    """The skin next to the new face already has its colours; the ear itself takes the photograph however near the face is"""
    paint = part(merita)
    beside_the_ear = paint.join(np.array([0.0, 2.0, 5.0, 9.0, 40.0]), np.full(5, 6.0))
    assert beside_the_ear[:2].max() == 0 and 0 < beside_the_ear[2] < 1 and beside_the_ear[3:].min() == 1
    assert paint.join(np.zeros(1), np.zeros(1)).min() == 1


def test_the_photograph_takes_the_hue_of_the_skin_around_it_before_it_fades_out(merita):
    """The ear is redder than the neck: its paint would end in a visible line"""
    grid = np.random.default_rng(0).uniform(-0.03, 0.03, (2000, 3))
    photo, skin = np.array([0.60, 0.35, 0.24]), np.array([0.48, 0.33, 0.25])
    cheek = np.tile([0.5, 0.35, 0.25], (500, 1))
    tone = part(merita).settle(grid, np.tile(photo, (2000, 1)), np.tile(skin, (2000, 1)), (cheek, cheek))
    place = np.zeros((1, 3))
    ear, edge = (photo * tone(place, np.array([o]))[0] for o in (0.0, 12.0))
    assert abs(ear[0] / ear[1] - photo[0] / photo[1]) < 0.05
    assert np.abs(edge - skin).max() < 0.01


def test_a_beard_that_ran_into_the_skin_does_not_give_the_hue(merita):
    rng = np.random.default_rng(0)
    grid = rng.uniform(-0.03, 0.03, (2000, 3))
    photo, skin, washed = np.array([0.80, 0.55, 0.44]), np.array([0.78, 0.56, 0.45]), np.array([0.74, 0.74, 0.76])
    cheek = np.tile(photo, (500, 1)), np.tile(skin, (500, 1))
    place = np.zeros((1, 3))
    for much in (0.4, 1.0):
        there = np.where((rng.random(2000) < much)[:, None], washed, skin)
        edge = photo * part(merita).settle(grid, np.tile(photo, (2000, 1)), there, cheek)(place, np.array([12.0]))[0]
        assert abs(edge[0] / edge[2] - skin[0] / skin[2]) < 0.12


def test_unseen_skin_beside_the_ear_takes_the_colour_of_the_skin(merita):
    rng = np.random.default_rng(0)
    ear, skin = rng.uniform(-0.005, 0.005, (500, 3)), rng.uniform(-0.005, 0.005, (200, 3)) + [0.02, 0, 0]
    red, brown = np.array([0.6, 0.35, 0.2]), np.array([0.48, 0.36, 0.28])
    place, old = np.array([[0.004, 0, 0], [0.008, 0, 0]]), np.full((2, 3), 0.4)
    colour = part(merita).unseen(place, old, np.array([0.0, 12.0]), (ear, np.tile(red, (500, 1))), (skin, np.tile(brown, (200, 1))))
    assert abs(colour[0, 0] / colour[0, 2] - red[0] / red[2]) < 0.05
    assert abs(colour[1, 0] / colour[1, 2] - brown[0] / brown[2]) < 0.05
    assert len(part(merita).unseen(place, old, np.zeros(2), (ear, np.tile(red, (500, 1))), (skin[:0], skin[:0]))) == 2


def test_what_shows_through_an_opening_has_the_tone_of_the_ear_and_no_dark_beside_it(merita):
    paint = part(merita)
    photo, dark = np.tile((0.5, 0.4, 0.3), (3, 1)), np.array((0.1, 0.1, 0.1))
    outside, hair = np.array((-5.0, -5.0, 3.0)), np.array((9.0, 0.0, 0.0))
    seen = paint.behind(photo, outside, hair, dark, np.array((1.2, 1.0, 1.0)))
    assert np.allclose(seen[0], (0.6, 0.4, 0.3))
    assert np.allclose(seen[1], dark)  # hair lies before the opening
    assert np.allclose(seen[2], (0.6, 0.4, 0.3))  # no dark spot beside the ear


def test_a_closed_hole_looks_like_the_skin_around_it(merita):
    paint = part(merita)
    points = np.stack(np.meshgrid(np.linspace(-0.005, 0.005, 11), np.linspace(-0.005, 0.005, 11), [0.0]), -1).reshape(-1, 3)
    colours = np.tile((0.7, 0.5, 0.4), (len(points), 1))
    rim = np.linalg.norm(points, axis=1) < 0.0021
    colours[rim] = (0.4, 0.4, 0.4)
    assert not rim[paint.like_around(points, colours, np.zeros(3))]


def test_hair_that_the_generator_painted_on_the_ear_is_no_shade(merita):
    seen = np.stack((np.linspace(0, 0.02, 40), np.zeros(40), np.zeros(40)), 1)
    skin, hair = np.tile([0.8, 0.55, 0.42], (40, 1)), np.tile([0.25, 0.22, 0.2], (40, 1))
    old = np.array([[0.25, 0.22, 0.2], [0.21, 0.19, 0.17], [0.05, 0.05, 0.05]])  # as dark as what was beside it, a little shade, a black spot
    out = part(merita).beside(np.array([[0.01, 0.004, 0]] * 3), old, seen, skin, hair)
    assert np.allclose(out.mean(1) / skin[0].mean(), [1, 0.85, 0.75], atol=0.01)


def test_a_glint_on_the_skin_before_the_ear_takes_the_colour_of_that_skin(merita):
    ear_paint = part(merita)
    y, x = np.mgrid[0:0.03:0.002, 0:0.03:0.002]
    skin, tone = np.c_[x.ravel(), y.ravel(), 0 * x.ravel()], np.array([0.72, 0.55, 0.45])
    glint = np.array([0.85, 0.88, 0.85])
    points = np.tile([0.01, 0.01, 0.0], (4, 1))
    out = ear_paint.without_glare(points, np.array([glint, glint, glint, tone]), np.array([5.0, -2.0, 16.0, 5.0]), skin, np.tile(tone, (len(skin), 1)))
    assert np.allclose(out[0], 1.1 * tone) and np.allclose(out[3], tone)  # as light as the skin that faces the lamp, and no lighter
    assert np.allclose(out[1], glint) and np.allclose(out[2], glint)  # the ear itself may shine, and further off it may be a white beard


def test_a_closed_opening_is_shaded_like_the_ear_around_it(merita):
    ear = np.random.default_rng(0).uniform(-0.01, 0.01, (300, 3))
    front, side = np.array([0.0, 0.6, 0.8]), np.array([[0.0, 1.0, 0.0]])
    normals = np.where(np.arange(300)[:, None] % 3 == 0, -front, front)  # the inner wall of the shell faces the other way
    assert np.allclose(part(merita).facing_like(np.zeros((1, 3)), side, ear, normals)[0], front, atol=0.05)
    assert part(merita).facing_like(np.zeros((1, 3)), side, ear[:0], normals[:0]) is side


def test_an_ear_found_on_the_wrong_side_is_looked_for_where_the_other_one_was(merita):
    mirrored = part(merita).mirrored
    assert mirrored([-14.0, -2.0, 1.1, 1.0, 0.1, 0.0, 3.0], [10.6, 1.5, 1.1, 1.0, 0.1, 0.0, 3.2]) is None
    assert mirrored([15.5, -6.8, 1.1, 1.0, -0.3, 0.0, 1.9], [16.5, 2.6, 1.1, 0.9, -0.2, 0.4, 2.6]) == ("right", (-16.5, 2.6))
    assert mirrored([-14.0, -2.0, 1.1, 1.0, 0.1, 0.0, 3.0], [-9.0, 1.5, 1.1, 1.0, 0.1, 0.0, 1.2]) == ("left", (14.0, -2.0))


def test_a_piece_of_the_photographed_ear_on_the_cheek_becomes_skin(merita):
    y, x = np.mgrid[0:0.03:0.002, 0:0.03:0.002]
    skin, tone = np.c_[x.ravel(), y.ravel(), 0 * x.ravel()], np.array([0.72, 0.55, 0.45])
    canal, points = np.array([0.2, 0.1, 0.06]), np.tile([0.01, 0.01, 0.0], (3, 1))
    out = part(merita).without_glare(points, np.tile(canal, (3, 1)), np.array([12.0, -4.0, 12.0]), skin, np.tile(tone, (len(skin), 1)), np.array([1.0, 1.0, 0.0]))
    assert np.allclose(out[0], 1.1 * tone) and np.allclose(out[1:], canal)  # the ear itself keeps its canal, and hair on the cheek is not touched


def test_an_outline_whose_lobe_hangs_too_low_lies_worse_than_one_that_ends_with_the_ear(merita):
    ear = part(merita)
    a = np.linspace(0, 2 * np.pi, 160, endpoint=False)
    ends = ear.ends(np.c_[20 * np.cos(a), 35 * np.sin(a)])
    assert all(10 < k.sum() < 50 for k in ends) and not (ends[0] & ends[1]).any()
    good = np.where(np.cos(a) > 0.5, 0.0, 2.4)  # no step at the front of the ear
    low = np.where(ends[0], 0.0, np.where(np.cos(a) > 0.6, 0.0, 3.6))  # a little better all around, but the lobe lies on the neck
    assert good.mean() < low.mean() and ear.fits(good, ends) > ear.fits(low, ends)


def test_the_search_starts_from_places_that_differ(merita):
    places = np.c_[np.r_[np.linspace(0, 0.5, 20), 3.0, 6.0]]
    assert part(merita).apart(np.r_[np.linspace(10, 9, 20), 5.0, 4.0], places) == [0, 20, 21]


def test_an_outline_that_goes_on_below_the_lobe_ends_with_it(merita):
    ear, px = part(merita), 3.0
    y, x = np.mgrid[:400, :400] / px
    height = 0.06 * y + 12.0 * (((x - 65) / 16) ** 2 + ((y - 60) / 30) ** 2 < 1)  # an ear that ends 90 mm down, on a neck that slopes
    a = np.linspace(0, 2 * np.pi, 160, endpoint=False)
    outline = lambda low: np.c_[65 + 16 * np.cos(a), 60 + np.where(np.sin(a) > 0, 30 + low, 30) * np.sin(a)] * px
    right, long = outline(0.0), outline(9.0)
    assert np.allclose(ear.ends_with_the_ear(right, height, px), right)
    assert np.allclose(ear.ends_with_the_ear(outline(3.0), height, px), outline(3.0))  # what the search for the edge does better
    out = ear.ends_with_the_ear(long, height, px) / px
    assert abs(out[:, 1].max() - 90) < 1.0 and np.allclose(out[a > np.pi + 0.2], long[a > np.pi + 0.2] / px)
    assert np.allclose(ear.ends_with_the_ear(right, np.zeros((400, 400)), px), right)


def test_an_ear_that_hair_covers_is_no_whole_ear(merita):
    ear = part(merita)
    a = np.linspace(0, 2 * np.pi, 160, endpoint=False)
    outline = lambda high: np.c_[30 * np.cos(a), high / 2 * np.sin(a)] * 3.0
    assert ear.whole(outline(58.0), 3.0) and not ear.whole(outline(27.0), 3.0)
    assert ear.fits(np.array([1.0, 3.0]), ()) == 2.0  # without ends all points count the same


def test_thick_hair_beside_an_ear_slopes_down_and_is_no_wall(merita):
    ear_paint = part(merita)
    outside = np.arange(-3, 40, 0.5)
    down = ear_paint.pressed(np.full(len(outside), 30.0), outside)
    left = 30 - down  # what still stands over the ear
    assert (left[outside <= 4] < 0.01).all() and (left[outside > 25] == 30).all()
    assert np.diff(left).max() / 0.5 < 2.6 and (np.diff(left) >= -1e-9).all()


def test_thin_hair_beside_an_ear_keeps_its_short_slope(merita):
    ear_paint = part(merita)
    outside = np.arange(-3, 40, 0.5)
    t = np.clip((outside - 4) / 4, 0, 1)
    assert np.allclose(ear_paint.pressed(np.full(len(outside), 3.0), outside), 3 * (1 - t * t * (3 - 2 * t)))
    assert (ear_paint.pressed(np.full(len(outside), -2.0), outside) == 0).all()
