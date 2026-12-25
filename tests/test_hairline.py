"""The rim of the photographed hair."""
import importlib

import numpy as np


def part(merita, name):
    return importlib.import_module(f"{merita.__name__}.moving_head.{name}")


def sheet(nx, ny, step=0.0015):
    x, y = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    i = (x * ny + y)[:-1, :-1].ravel()
    return np.stack((x.ravel() * step, y.ravel() * step, 0 * x.ravel()), 1), np.stack((i, i + ny, i + ny + 1, i + 1), 1)


def test_a_small_piece_behind_the_thin_rim_is_a_crumb(merita):
    hairline = part(merita, "hairline")
    points, quads = sheet(80, 40)
    share = np.ones(len(points))
    share[(points[:, 0] > 0.0975) & (points[:, 0] < 0.1035)] = 0.4  # the rim between the hair and a piece of 1.5 x 6 cm
    big = hairline.crumbs(points, quads, share)
    assert (big == -1).all()  # a lock of 9 cm2 is no crumb
    share[(points[:, 0] > 0.10) & (points[:, 1] > 0.02)] = 0.1
    piece = hairline.crumbs(points, quads, share)
    crumb = piece >= 0
    assert crumb.sum() > 50 and points[crumb][:, 0].min() > 0.10 and points[crumb][:, 1].max() < 0.021 and len(np.unique(piece)) == 2
    near = hairline.around(points, points[crumb], points[(share > 0.7) & ~crumb])
    assert near[crumb].all() and not near[(share > 0.7) & ~crumb].any()


def test_only_hair_that_lies_on_the_skin_takes_its_colour(merita):
    shown = part(merita, "hairline").skin_shines_through(np.array([-0.002, 0.0005, 0.002, 0.006]))
    assert shown[0] == shown[1] == 1 and 0.4 < shown[2] < 0.6 and shown[3] == 0


def test_the_skin_next_to_the_hair_shows_the_photograph(merita):
    share = part(merita, "hairline").photo_share(np.array([0.0, 1.9, 3.25, 5.0]))
    assert share[0] == share[1] == 1 and 0.4 < share[2] < 0.6 and share[3] == 0


def test_only_what_has_the_new_face_behind_it_stands_before_it(merita):
    face, _ = sheet(20, 20, 0.003)
    points = np.array([[0.03, 0.03, 0.004], [0.03, 0.03, -0.004], [0.03, 0.03, 0.03], [0.065, 0.03, 0.004], [0.03, 0.03, 0.001]])
    assert part(merita, "hairline").before_face(points, face, np.tile([0.0, 0, 1], (len(face), 1))).tolist() == [True, False, False, False, False]


def test_what_the_cut_leaves_loose_goes_but_not_what_was_loose_before(merita):
    hairline = importlib.import_module(f"{merita.__name__}.moving_head.hairline")
    x, y = np.meshgrid(np.arange(21) * 0.005, np.arange(21) * 0.005)
    points = np.stack((x.ravel(), y.ravel(), 0 * x.ravel()), 1)
    i = (np.arange(20)[:, None] * 21 + np.arange(20)).ravel()
    faces = np.r_[np.c_[i, i + 1, i + 22], np.c_[i, i + 22, i + 21]]
    middle = points[faces].mean(1)
    button = np.array([[0.2, 0, 0], [0.21, 0, 0], [0.2, 0.01, 0]])
    # the right half has points of its own along the shared edge, as two parts of one model have
    right = middle[:, 0] > 0.05
    points = np.r_[points, points, button]
    faces = np.r_[faces + np.where(right, 21 * 21, 0)[:, None], [[882, 883, 884]]]
    kept = np.ones(len(faces), bool)
    d = np.abs(middle[:, :2] - [0.05, 0.05]).max(1)
    kept[:-1] = (d < 0.009) | (d > 0.021)
    loose = hairline.loose(points, faces, kept)
    assert (loose[:-1] == (d < 0.009)).all() and loose.any()
    assert not loose[-1]


def test_skin_beside_the_hair_goes_just_under_it(merita):
    hairline = importlib.import_module(f"{merita.__name__}.moving_head.hairline")
    up = np.array([0.4, -0.3, -2.0, 9.0, 0.4, 0.4]) * 1e-3
    distance = np.array([1.0, 2.0, 2.0, 9.5, 8.0, 1.0]) * 1e-3
    share = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 0.2])
    # through the hair, just under it, deep under it, far above, far beside, beside the rim that is under the skin itself
    assert np.allclose(hairline.press_beside(up, distance, share) * 1e3, [1.2, 0.5, 0, 0, 0, 0])


def test_only_small_spots_of_hair_that_come_through_the_face_are_chips(merita):
    hairline = importlib.import_module(f"{merita.__name__}.moving_head.hairline")
    x, y = np.meshgrid(np.arange(41) * 0.001, np.arange(41) * 0.001)
    points = np.stack((x.ravel(), y.ravel(), 0 * x.ravel()), 1)
    i = (np.arange(40)[:, None] * 41 + np.arange(40)).ravel()
    quads = np.c_[i, i + 1, i + 42, i + 41]
    height = np.where(points[:, 0] < 0.03, -0.001, np.inf)  # the right side lies beside the face
    spot = np.linalg.norm(points[:, :2] - [0.01, 0.01], axis=1) < 0.0021
    lock = (points[:, 0] > 0.02) & (points[:, 1] > 0.03)
    height[spot | (lock & np.isfinite(height))] = 0.0004
    assert (hairline.chips(points, quads, height) == spot).all()
    triangles = np.r_[quads[:, :3], quads[:, [0, 2, 3]]]
    assert (hairline.chips(points, triangles, height) == spot).all()  # the old surface has triangles


def test_strands_have_no_root_where_the_hair_shows_skin(merita):
    hairline = importlib.import_module(f"{merita.__name__}.moving_head.hairline")
    shows = np.array([[0, 0, 0, 0], [0, 0, 0.1, 0], [0.5, 0, 0, 0], [1, 1, 1, 1]], float)
    share = hairline.rooted(shows)
    assert share[0] == 1 and share[1] > 0.4 and share[2] == share[3] == 0


def test_the_ragged_edge_of_a_cut_goes_where_the_hair_lies_behind_it(merita):
    hairline = importlib.import_module(f"{merita.__name__}.moving_head.hairline")
    faces = np.array([[0, 1, 2], [1, 2, 3], [2, 3, 4], [3, 4, 5]])
    cut = np.array([True, False, False, False])
    assert hairline.ragged(faces, cut, np.array([1, 1, 1, 1, 0, 0], bool)).tolist() == [False, True, False, False]
    assert not hairline.ragged(faces, cut, np.zeros(6, bool)).any()  # nothing behind: that would be a hole
    assert not hairline.ragged(faces, np.zeros(4, bool), np.ones(6, bool)).any()


def test_hair_level_with_the_face_sinks_and_the_rest_stays(merita):
    hairline = importlib.import_module(f"{merita.__name__}.moving_head.hairline")
    sink = hairline.sink(np.array([-5.0, -0.5, 0.1, 2.0]) * 1e-3)
    assert np.allclose(sink * 1e3, [0, 1.0, 1.6, 0])


def test_a_spot_that_the_lift_brings_through_the_face_goes_back_under_it(merita):
    hairline = importlib.import_module(f"{merita.__name__}.moving_head.hairline")
    x, y = np.meshgrid(np.arange(20) * 2e-3, np.arange(20) * 2e-3)
    face = np.stack((x.ravel(), y.ravel(), np.zeros(400)), 1)
    out = np.tile([0.0, 0, 1], (400, 1))
    points = face + [0.7e-3, 0.7e-3, -2e-3]
    k = np.arange(400).reshape(20, 20)
    quads = np.stack((k[:-1, :-1], k[:-1, 1:], k[1:, 1:], k[1:, :-1]), -1).reshape(-1, 4)
    points[k[10, 10:12], 2] = 1.2e-3
    moved, spot = hairline.under_face(points, quads, face, out)
    assert spot.sum() == 2 and np.allclose(moved[:, 2], -2e-3)
    points[k[:, 12:], 2] = 1.2e-3  # hair that lies on the face stays
    moved, spot = hairline.under_face(points, quads, face, out)
    assert not spot[k[:, 12:]].any() and np.allclose(moved[k[:, 12:]], points[k[:, 12:]])


def test_strands_that_wander_in_a_crease_are_told_from_curved_ones(merita):
    t = np.linspace(0, 1, 9)
    straight = np.stack((t * 0.01, 0 * t, 0 * t), 1)
    bow = 0.006 * np.stack((np.sin(t * np.pi / 2), 1 - np.cos(t * np.pi / 2), 0 * t), 1)
    lost = np.stack((0.002 * (np.arange(9) % 2), 0.0005 * t, 0 * t), 1)
    point = np.zeros((9, 3))
    assert part(merita, "hairline").turns_back(np.stack((straight, bow, lost, point))).tolist() == [False, False, True, False]


def edge_of_hair(hair=(0.08, 0.06, 0.05), skin=(0.75, 0.55, 0.42), px=4.0, over=8, size=400):
    """dark hair on the left, skin on the right; the mask goes `over` pixels too far onto the skin"""
    picture = np.tile(np.asarray(skin, "f4"), (size, size, 1))
    picture[:, :200] = hair
    picture += np.random.default_rng(0).normal(0, 0.01, picture.shape).astype("f4")
    mask = np.zeros((size, size), bool)
    mask[:, : 200 + over] = True
    return picture, mask, np.zeros((size, size), bool), px


def test_skin_inside_the_hair_mask_is_no_hair(merita):
    hairline = part(merita, "hairline")
    picture, mask, ground, px = edge_of_hair()
    sure = hairline.sure_hair(picture, mask, ground, px)
    assert not sure[:, 201:].any() and sure[:, 1:198].mean() > 0.995


def test_hair_as_light_as_the_skin_keeps_its_mask(merita):
    hairline = part(merita, "hairline")
    picture, mask, ground, px = edge_of_hair(hair=(0.70, 0.52, 0.38))
    assert (hairline.sure_hair(picture, mask, ground, px) == mask).all()


def test_light_locks_inside_the_hair_stay_hair(merita):
    hairline = part(merita, "hairline")
    picture, mask, ground, px = edge_of_hair()
    picture[:, 60:80] = (0.6, 0.55, 0.5)  # a grey streak 30 mm from the skin
    assert hairline.sure_hair(picture, mask, ground, px)[:, 60:80].all()


def test_light_shines_through_at_the_outline_but_a_grey_streak_at_the_forehead_is_hair(merita):
    hairline = part(merita, "hairline")
    px = 4.0
    light = np.full((400, 400), 0.2, "f4")
    ground, hair = np.zeros((2, 400, 400), bool)
    ground[:40], hair[40:300] = True, True  # hair of 65 mm above the forehead
    light[:40], light[300:] = 1.0, 0.7
    light[60:70, np.arange(400) % 8 < 4] = 0.8  # the background between the curls, 5 mm inside
    light[270:274] = 0.6  # a grey streak 4 mm above the skin
    through = hairline.shines_through(light, hair, ground, px)
    assert through[61:69, 10:-10].mean() > 0.8 and not through[262:].any()


def test_grey_hair_at_the_temple_is_no_background(merita):
    hairline = part(merita, "hairline")
    ground, hair = np.zeros((2, 400, 400), bool)
    ground[:, :40], hair[:, 40:120] = True, True  # hair of 20 mm between the background and the skin
    hair[:150, 120:] = True
    light = np.where(ground, 1.0, 0.3).astype("f4")
    light[150:, 85:120] = 0.6
    assert not hairline.shines_through(light, hair, ground, 4.0)[160:, 85:].any()


def test_the_background_between_the_neck_and_the_hair_before_it_is_no_grey_hair(merita):
    hairline = part(merita, "hairline")
    ground, hair = np.zeros((2, 400, 400), bool)
    ground[:, :40], hair[:, 40:120] = True, True
    hair[:150, 120:] = True
    light = np.where(ground, 1.0, 0.1).astype("f4")
    light[200:, 85:120] = 0.6
    light[200:, 75:85] = 0.25  # half hair, half background
    found = hairline.shines_through(light, hair, ground, 4.0, chin=190)
    assert found[205:, 78:115].mean() > 0.95 and not found[:180, 60:].any()
    assert not hairline.shines_through(light, hair, ground, 4.0, chin=400)[205:, 85:].any()


def test_the_thin_band_between_hair_and_background_is_no_skin(merita):
    hairline = part(merita, "hairline")
    px = 4.0
    ground, hair = np.zeros((2, 400, 400), bool)
    ground[:40], hair[46:] = True, True  # 6 pixels that neither mask has
    light = np.full((400, 400), 0.2, "f4")
    light[:46] = 1.0
    light[60:70, np.arange(400) % 8 < 4] = 0.8
    picture = np.repeat(light[..., None], 3, 2)
    assert hairline.shines_through(light, hair, ground, px)[61:69, 10:-10].mean() > 0.8
    assert (hairline.sure_hair(picture, hair, ground, px) == hair).all()


def test_a_light_temple_does_not_hide_the_background_in_black_hair(merita):
    hairline = part(merita, "hairline")
    px = 4.0
    ground, hair = np.zeros((2, 500, 500), bool)
    ground[:40], hair[40:400] = True, True
    light = np.full((500, 500), 0.12, "f4")
    light[:40], light[400:] = 1.0, 0.7
    light[260:400, 300:] = 0.55  # skin between short hair, far from the outline
    light[60:70, np.arange(500) % 8 < 4] = 0.6  # the background between the curls
    through = hairline.shines_through(light, hair, ground, px)
    assert through[61:69, 10:-10].mean() > 0.8 and not through[262:].any()


def test_near_the_face_the_front_portrait_decides(merita):
    hairline = part(merita, "hairline")
    share = np.array([[0.2, 0.8], [0.2, 0.8], [0.0001, 0.9999]])
    w = hairline.front_first(share, 0, np.array([0.0, 0.05, 0.0]))
    assert w[0, 0] > 0.55 and np.allclose(w[1], share[1]) and w[2, 0] < 0.01  # what the front does not see stays with the side
    assert np.allclose(w.sum(1), 1)


def test_strands_that_leave_the_hair_body_are_found(merita):
    hairline = importlib.import_module(f"{merita.__name__}.moving_head.hairline")
    x, y = np.meshgrid(np.arange(0, 0.05, 0.002), np.arange(0, 0.05, 0.002))
    sheet = np.stack((x.ravel(), y.ravel(), 0 * x.ravel()), 1)
    along = np.linspace(0, 1, 9)[:, None]
    lies = np.array((0.01, 0.01, 0.001)) + along * (0.02, 0.0, 0.002)
    leaves = np.array((0.045, 0.01, 0.001)) + along * (0.03, 0.0, 0.0)
    curl = np.array((0.02, 0.01, 0.001)) + along * (0.0, 0.0, 0.015)
    assert hairline.astray(np.stack((lies, leaves, curl)), sheet, np.array((0.01, 0.01, 0.02))).tolist() == [False, True, False]


def test_the_background_behind_a_fringe_beside_the_forehead_is_not_grey_hair(merita):
    hairline = importlib.import_module(f"{merita.__name__}.moving_head.hairline")
    px, size = 4.0, 400
    light = np.full((size, size), 0.2, "f4")
    ground, hair = np.zeros((size, size), bool), np.ones((size, size), bool)
    ground[:, 300:] = True  # to the right the white background, below the forehead
    light[ground] = 0.97
    hair[ground] = False
    hair[300:, :300] = False
    light[300:, :300] = 0.6
    light[270:290, 240:250] = 0.92  # a gap in the fringe
    light[270:290, 200:210] = 0.60  # a grey lock at the forehead
    found = hairline.shines_through(light, hair, ground, px)
    assert found[275:285, 243:247].all()
    assert not found[275:285, 203:207].any()


def test_a_curl_chooses_its_portrait_by_the_hair_around_it(merita):
    from scipy.sparse import coo_matrix

    hairline, n = part(merita, "hairline"), 60
    at = np.arange(n * n).reshape(n, n)
    e = np.concatenate([np.stack((at[:-1].ravel(), at[1:].ravel()), 1), np.stack((at[:, :-1].ravel(), at[:, 1:].ravel()), 1)])
    near = coo_matrix((np.ones(2 * len(e)), (e.ravel(), e[:, ::-1].ravel())), shape=(n * n,) * 2).tocsr()
    count = np.asarray(near.sum(1))
    tilt = 1.2 * np.sin(np.arange(n) * 2 * np.pi / 6)  # curls 6 points wide, up to 60 degrees
    normals = np.tile(np.stack((np.sin(tilt), 0 * tilt, np.cos(tilt)), 1), (n, 1))
    out = hairline.broad(normals, lambda x: (near @ x) / count)
    assert normals[:, 2].min() < 0.6 and out.reshape(n, n, 3)[:, 10:-10, 2].min() > 0.98  # at its rim the hair ends in the middle of a curl


def test_skin_in_the_shadow_of_grey_hair_is_no_hair(merita):
    hairline = part(merita, "hairline")
    picture, mask, ground, px = edge_of_hair(hair=(0.62, 0.58, 0.54), skin=(0.85, 0.60, 0.50), over=16)
    picture[:, 200:216] *= 0.7  # the shadow, as dark as the hair
    sure = hairline.sure_hair(picture, mask, ground, px)
    assert not sure[20:-20, 204:216].any() and sure[20:-20, :194].all()


def test_skin_under_thin_grey_hair_is_found_but_not_under_hair_of_its_own_hue(merita):
    hairline = part(merita, "hairline")
    picture, mask, ground, px = edge_of_hair(hair=(0.62, 0.58, 0.54), skin=(0.85, 0.60, 0.50), over=16)
    picture[:, 170:200] = (0.62, 0.43, 0.35)  # thin hair, the skin comes through
    thin = hairline.thin(picture, mask, ground, px)
    assert thin[20:-20, 172:198].all() and not thin[:, :166].any()
    brown, mask, ground, px = edge_of_hair(hair=(0.40, 0.29, 0.23), skin=(0.85, 0.60, 0.50), over=16)
    assert not hairline.thin(brown, mask, ground, px).any()


def test_the_light_strands_of_grey_hair_are_no_background(merita):
    hairline = part(merita, "hairline")
    ground, hair = np.zeros((2, 400, 400), bool)
    ground[:40], hair[40:240] = True, True  # 50 mm of hair above the forehead, light and dark strands
    light = np.where(np.arange(400) % 20 < 10, 0.5, 0.8)[None].repeat(400, 0).astype("f4")
    light[140:240] *= 0.7  # further in it lies in its own shadow
    light[ground], light[240:] = 1.0, 0.7
    light[60:70] = 0.98
    through = hairline.shines_through(light, hair, ground, 4.0)
    assert through[61:69, 10:-10].all() and not through[80:].any()


def test_beside_the_new_face_its_colour_goes_on(merita):
    hairline = part(merita, "hairline")
    x, y = np.meshgrid(np.arange(20) * 0.001, np.arange(20) * 0.001)
    face = np.stack((-x.ravel(), y.ravel(), 0 * x.ravel()), 1)
    skin, hair = np.array([0.8, 0.6, 0.5]), np.array([0.4, 0.25, 0.15])
    points = np.array([[0.001, 0.01, 0], [0.005, 0.01, 0], [0.012, 0.01, 0]])
    out = hairline.face_goes_on(points, np.tile(hair, (3, 1)), face, np.tile(skin, (len(face), 1)))
    assert np.allclose(out[0], skin) and (out[1] > hair).all() and (out[1] < skin).all() and np.allclose(out[2], hair)
    assert hairline.face_goes_on(points, np.tile(hair, (3, 1)), face[:0], np.zeros((0, 3))).shape == (3, 3)


def test_a_lump_that_hangs_past_the_photographed_edge_has_the_colour_of_thick_hair(merita):
    clear = part(merita, "hairline").stands_clear
    assert clear(np.array([0.001]), np.array([0.002]))[0] == 1 and clear(np.array([0.012]), np.array([1.0]))[0] == 1
    assert clear(np.array([0.001]), np.array([0.015]))[0] == 0  # hair on the skin at an ordinary hairline shows the skin through it


def test_a_flat_lump_on_the_forehead_past_the_photographed_hairline_is_pressed_and_a_fringe_is_not(merita):
    lumps = part(merita, "hairline").forehead_lumps
    x, y = (a.ravel() for a in np.meshgrid(np.arange(20) * 0.002, 0.05 + np.arange(10) * 0.002))
    points, low = np.c_[x, y, 0 * x], np.ones(200, bool)
    assert lumps(points, low, np.full(200, 0.009), np.zeros(200), 0.0).all()
    assert not lumps(points, low, np.full(200, 0.009), np.ones(200), 0.0).any()  # the portraits show hair there
    assert not lumps(points, low, np.full(200, 0.009), np.zeros(200), 0.06).any()  # not above the eyes
    fringe = lumps(points, low, 0.002 + 0.8 * x, np.zeros(200), 0.0)
    assert fringe[x < 0.004].all() and not fringe[x > 0.012].any()


def test_flat_hair_beside_a_pressed_lump_rises_from_the_skin(merita):
    down = part(merita, "hairline").slope(np.array([0.0, 0.010, 0.030]), np.array([0.008, 0.008, 0.008]))
    assert np.isclose(down[0], 0.0075) and np.isclose(down[1], 0.0035) and down[2] == 0


def test_a_fringe_between_the_forehead_and_the_background_is_not_grey_hair(merita):
    light, hair, ground = np.full((400, 400), 0.03, "f4"), np.zeros((400, 400), bool), np.zeros((400, 400), bool)
    hair[:, 100:380], ground[:, 380:] = True, True
    light[:, :100], light[:, 380:] = 0.5, 1.0  # skin, black hair, white wall
    hair[200:, 100:345] = False  # below, the hair is a fringe 35 px wide with skin behind it
    light[200:, :345] = 0.5
    light[300:306, 352:358] = 0.5  # half white: the wall between two curls
    light[100:106, 110:116] = 0.5  # a grey strand at the temple, far from the wall
    found = part(merita, "hairline").shines_through(light, hair, ground, 4.0)
    assert found[302, 355] and not found[102, 112]


def test_below_the_chin_gaps_next_to_gaps_are_background_too_but_a_highlight_deep_in_the_hair_is_not(merita):
    hairline, px = part(merita, "hairline"), 2.0
    rng = np.random.default_rng(3)
    light = 0.06 + 0.02 * rng.random((400, 400)).astype("f4")
    hair, ground = np.zeros((400, 400), bool), np.zeros((400, 400), bool)
    hair[:, 60:] = True
    ground[:, :60] = True
    light[:, :60] = 0.98
    gaps = [70, 82, 94, 106, 118, 128]  # between single locks, 5 mm apart: the last one 34 mm from the outline
    for x in gaps:
        light[220:320, x : x + 5] = 0.5
    light[220:320, 300:305] = 0.5  # a highlight, 120 mm further in
    light[40:140, 118:133] = 0.5  # grey hair at the temple, above the chin
    found = hairline.shines_through(light, hair, ground, px, chin=200)
    assert all(found[225:315, x : x + 5].mean() > 0.95 for x in gaps)
    assert not found[:, 290:].any() and not found[40:140, 118:133].any()


def test_a_closed_gap_as_white_as_the_background_is_no_skin(merita):
    light = np.full((60, 60), 0.6, "f4")
    ground = np.zeros((60, 60), bool)
    ground[:, :10], light[:, :10] = True, 0.98
    light[20:40, 30:50] = 0.97
    white = part(merita, "hairline").as_white_as(light, ground)
    assert white[20:40, 30:50].all() and not white[:15, 12:].any()
    assert not part(merita, "hairline").as_white_as(light, np.zeros((60, 60), bool)).any()


def test_skin_between_long_hair_is_found_beside_a_black_shirt_too(merita):
    thin = part(merita, "hairline").thin
    picture = np.full((400, 400, 3), 1.0, "f4")
    ground = np.ones((400, 400), bool)
    picture[60:150, 200:260], picture[150:, 40:330] = [0.85, 0.65, 0.52], [0.08, 0.08, 0.08]  # a face, and a shirt that is much larger
    picture[60:300, 80:200] = [0.06, 0.065, 0.075]
    picture[90:140, 184:190] = [0.40, 0.30, 0.24]  # skin behind a lock that hangs before the cheek, 10 mm inside the mask
    ground[60:150, 80:260], ground[150:, 40:330] = False, False
    hair = np.zeros((400, 400), bool)
    hair[60:300, 80:200] = True
    assert not thin(picture, hair, ground, 1.2).any()  # the shirt has the hue of the hair
    found = thin(picture, hair, ground, 1.2, chin=150)
    assert found[95:135, 185:189].all() and not found[:, 80:180].any()
