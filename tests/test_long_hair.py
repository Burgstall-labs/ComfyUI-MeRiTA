"""Long hair gets larger pictures, and its lower part is not tied to the head."""
import importlib

import cv2
import numpy as np
from PIL import Image
import torch

from rig_fixture import _write


def part(merita, name):
    return importlib.import_module(f"{merita.__name__}.moving_head.{name}")


def standing(hair_rows, back, shirt=(40, 120, 90), size=800):
    """a figure of 700 rows on white: hair, skin, shirt and trousers"""
    view = np.full((size, size, 3), 250, np.uint8)
    view[165:750, 340:460] = shirt
    view[400:750, 340:460] = (50, 60, 110)
    view[60:172, 365:435] = (220, 180, 150)
    view[50:75, 360:440] = (120, 60, 30)
    if back:
        view[50 : 50 + hair_rows, 355:445] = (120, 60, 30)
    else:  # hair on both sides of the face
        view[50 : 50 + hair_rows, 350:368] = view[50 : 50 + hair_rows, 432:450] = (120, 60, 30)
    return view


def test_hair_that_ends_above_the_shoulders_needs_no_larger_picture(merita):
    views = {name: standing(90, name == "back") for name in ("front", "right", "left", "back")}
    assert part(merita, "pipeline").long_hair(views) is None


def test_the_length_of_long_hair_is_measured(merita):
    views = {name: standing(230, name == "back") for name in ("front", "right", "left", "back")}
    assert abs(part(merita, "pipeline").long_hair(views) - 230 / 700) < 0.02


def test_a_shirt_in_the_colour_of_the_hair_does_not_make_it_long(merita):
    views = {name: standing(90, name == "back", (120, 60, 30)) for name in ("front", "right", "left", "back")}
    assert part(merita, "pipeline").long_hair(views) is None


def test_crop_node_adds_larger_pictures_for_long_hair(merita):
    module = importlib.import_module(f"{merita.__name__}.head_nodes")
    images = {name: torch.from_numpy(standing(230, name == "back").astype(np.float32) / 255)[None] for name in ("front", "right", "back", "left")}
    views, back, crops = module.MeRiTA_HeadCrops.execute(**images).args
    assert len(views) == 6 and all(view.shape == (1, 1024, 1024, 3) for view in (*views, back))
    assert set(crops) == {"front", "right", "left", "back", "hair", "hair_length"} and set(crops["hair"]) == {"front", "right", "left", "back"}
    x, y, side = crops["hair"]["front"]
    assert side > 1.5 * crops["front"][2] and y + side > 50 + 230  # all of the hair is in it
    assert crops["back"] == crops["hair"]["back"]


def scenery(size=2048):
    rng = np.random.default_rng(3)
    noise = cv2.resize(rng.integers(0, 255, (64, 64, 3), dtype=np.uint8), (size, size), interpolation=cv2.INTER_CUBIC)
    return cv2.GaussianBlur(noise, (0, 0), 3)


def cut(view, crop):
    x, y, side = crop
    return cv2.resize(view[y : y + side, x : x + side], (1024, 1024), interpolation=cv2.INTER_AREA)


def test_the_camera_of_the_larger_picture_shows_the_same_place(merita):
    module = part(merita, "long_hair")
    view, crop, larger = scenery(), (700, 300, 500), (400, 200, 1000)
    point = np.array([912.0, 541.0])  # in the view
    pixel = lambda c: (point - c[:2]) * 1024 / c[2]
    cameras = np.array([[0.1, 0.2, 0.3, 7.0, *pixel(crop)]])
    moved = np.roll(cut(view, larger), (6, -4), (0, 1))  # the second restoration drew everything a little aside
    out = module.larger_cameras(cameras, ["front"], {"front": cut(view, crop)}, {"front": moved}, {"front": crop, "hair": {"front": larger}})
    assert np.allclose(out[0, :3], cameras[0, :3]) and abs(np.exp(out[0, 3] - 7) - 0.5) < 0.005
    assert np.abs(out[0, 4:] - (pixel(larger) + [-4, 6])).max() < 1.0


def test_pictures_that_do_not_match_leave_the_measured_place(merita):
    module = part(merita, "long_hair")
    guess = np.array([0.5, 200.0, 100.0])
    assert np.allclose(module.settle(np.full((1024, 1024, 3), 200, np.uint8), scenery(1024), guess), guess)


def test_nodes_take_the_first_three_pictures_for_the_face(merita):
    module = importlib.import_module(f"{merita.__name__}.head_nodes")
    assert module._face_and_hair([1, 2, 3]) == ([1, 2, 3], None)
    assert module._face_and_hair([1, 2, 3, 4, 5, 6]) == ([1, 2, 3], [4, 5, 6])


def test_the_choice_of_four_bones_does_not_jump(merita):
    """Five bones along a line: where the fourth and the fifth change places the surface must not tear"""
    four = part(merita, "under_hair").four_bones
    t = np.linspace(0, 1, 2001)[:, None]
    weights = np.hstack((0.4 + 0 * t, 0.3 + 0 * t, 0.15 + 0 * t, 0.12 * t + 0.015, 0.12 * (1 - t) + 0.015))
    bones, share = four(weights)
    full = np.zeros_like(weights)
    np.put_along_axis(full, bones, share, 1)
    assert np.allclose(full.sum(1), 1) and bones.shape == (2001, 4)
    assert np.abs(np.diff(full, axis=0)).max() < 0.001
    few = np.array([[0.7, 0.3, 0, 0, 0]])
    bones, share = four(few)
    assert sorted(bones[0, share[0] > 0]) == [0, 1] and np.allclose(sorted(share[0]), [0, 0, 0.3, 0.7])


def test_what_lies_deep_under_the_hair_is_found(merita):
    x = np.stack(np.meshgrid(np.linspace(-0.05, 0.05, 101), np.linspace(-0.05, 0.05, 101)), -1).reshape(-1, 2)
    hair = np.c_[x, np.zeros(len(x))]
    share = (np.abs(x).max(1) < 0.045).astype(float)  # its edge
    old = np.array([[0, 0, -0.003], [0.04, 0, -0.003], [0, 0, -0.03], [0, 0.01, 0.002]])
    assert part(merita, "under_hair").buried(old, hair, share).tolist() == [True, False, False, True]


def test_below_the_chin_colour_and_portraits_decide_together(merita):
    module = part(merita, "long_hair")
    y = np.repeat(np.linspace(1.6, 1.0, 201), 67)
    points = np.c_[np.tile(np.linspace(-0.1, 0.1, 67), 201), y, np.zeros(len(y))]
    shown = (y > 1.2).astype(float)  # the portraits show hair to here
    colour = (y > 1.15).astype(float)  # the generated hair hangs lower
    speck = (np.abs(points[:, 0] - 0.05) < 0.004) & (np.abs(y - 1.4) < 0.004)
    shown[speck] = colour[speck] = 0
    field = lambda v, mm: np.array([v[np.linalg.norm(points - p, axis=1) < mm * 2.5e-3].mean() for p in points])
    hair = module.below_the_chin(points, shown, np.ones(len(y)), colour, field, 1.5, shown > 0.5)
    assert hair[(y > 1.17)].all() and not hair[y < 1.13].any()
    # a dark spot on the sleeve has nothing to do with it
    sleeve = np.linalg.norm(points[:, :2] - [0.05, 1.04], axis=1) < 0.012
    assert not module.below_the_chin(points, shown, np.ones(len(y)), np.where(sleeve, 1, colour), field, 1.5, shown > 0.5)[y < 1.13].any()


def test_a_hole_in_the_hair_does_not_open_what_is_under_it(merita):
    module = part(merita, "under_hair")
    n = 60
    x = np.stack(np.meshgrid(np.arange(n), np.arange(n), indexing="ij"), -1).reshape(-1, 2) * 0.002
    q = np.arange(n * n).reshape(n, n)
    quads = np.stack((q[:-1, :-1], q[1:, :-1], q[1:, 1:], q[:-1, 1:]), -1).reshape(-1, 4)
    middle = x[quads].mean(1)
    torn = quads[np.linalg.norm(middle - 0.06, axis=1) > 0.008]
    border = module.border(torn, len(x))
    distance = np.linalg.norm(x - 0.06, axis=1)
    assert border[(distance > 0.008) & (distance < 0.0095)].any() and border[0] and not border[(distance > 0.013) & (distance < 0.05)].any()
    old = np.array([[0.06, 0.06, -0.004], [0.03, 0.06, -0.004]])
    assert module.buried(old, np.c_[x, 0 * x[:, 0]], np.where(border, 0, 1.0)).tolist() == [False, True]


def test_the_ends_of_long_hair_take_the_picture_in_the_tone_of_the_garment(merita):
    rng = np.random.default_rng(1)
    module = part(merita, "long_hair")
    points = np.c_[rng.uniform(-0.1, 0.1, 6000), rng.uniform(1.0, 1.3, 6000), np.zeros(6000)]
    hair, garment = points[:, 1] > 1.2, np.ones(len(points), bool)
    old = np.where(hair[:, None], [0.4, 0.25, 0.1], [0.1, 0.5, 0.45])
    stain = (np.linalg.norm(points[:, :2] - [0, 1.12], axis=1) < 0.01).astype(float)
    shown = old + [-0.05, -0.1, 0.1]  # the picture is a little darker and bluer
    amount, offset = module.ends(points, hair, garment, stain, old, shown, np.ones(len(points)))
    y = points[:, 1]
    assert (amount[(y < 1.2) & (y > 1.17)] > 0.95).all() and (amount[(y < 1.1)] == 0).all() and (amount[hair] == 0).all()
    assert (amount[(stain > 0)] > 0.95).all() and np.allclose(offset, [0.05, 0.1, -0.1], atol=0.01)


def test_only_hair_and_garment_are_taken_from_the_picture(merita):
    module, rng = part(merita, "long_hair"), np.random.default_rng(2)
    around = lambda c: np.clip(np.array(c) + rng.normal(0, 0.03, (500, 3)), 0, 1)
    hair, cloth, skin = (around(c) for c in ([0.35, 0.2, 0.1], [0.1, 0.45, 0.42], [0.85, 0.65, 0.55]))
    shows = module.shows(hair, cloth, np.r_[skin, np.tile([0.97, 0.97, 0.97], (50, 1))])
    trust, fabric = shows(np.array([[0.34, 0.2, 0.1], [0.1, 0.44, 0.4], [0.84, 0.66, 0.55], [0.96, 0.97, 0.98], [0.22, 0.32, 0.26]]))
    assert (trust[[0, 1, 4]] > 0.9).all() and (trust[[2, 3]] < 0.1).all()
    assert fabric[0] < 0.1 and fabric[1] > 0.9 and 0.1 < fabric[4] < 0.9


def test_the_colour_of_a_point_is_read_the_right_way_up(merita, tmp_path):
    """The first row of the picture is v = 0"""
    edit, labels = part(merita, "glb_edit"), part(merita, "hair_labels")
    path = str(tmp_path / "rig.glb")
    _write(path, 0.04, textured=True)
    d, b = edit.load(path)
    count = d["accessors"][d["meshes"][0]["primitives"][0]["attributes"]["POSITION"]]["count"]
    writer = edit.Writer(d, b)
    picture = np.zeros((8, 8, 3), "u1")
    picture[:4, :, 0] = picture[4:, :, 1] = 255
    uv = np.full((count, 2), 0.5, "f4")
    uv[:, 1] = np.where(np.arange(count) < 10, 0.25, 0.75)
    d["meshes"][0]["primitives"][0]["attributes"]["TEXCOORD_0"] = writer.accessor(uv, "VEC2", 34962)
    d["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"]["index"] = writer.png(Image.fromarray(picture))
    writer.save(path)
    d, b = edit.load(path)
    colour = labels.surface_colour(d, b, d["meshes"][0]["primitives"][0], np.arange(20))
    assert np.allclose(colour[:10], [1, 0, 0]) and np.allclose(colour[10:], [0, 1, 0])


def test_small_holes_in_the_sheet_of_hair_are_found(merita):
    module = part(merita, "long_hair")
    n = 60
    at = np.stack(np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij"), -1).reshape(-1, 2) * 0.004
    k = np.arange(n * n)
    k = k // n * (n + 1) + k % n
    quads = np.stack([k, k + n + 1, k + n + 2, k + 1], 1)
    middle = at[quads].mean(1)
    hole = np.linalg.norm(middle - [0.08, 0.12], axis=1) < 0.012
    opening = np.linalg.norm(middle - [0.16, 0.06], axis=1) < 0.05
    outside = middle[:, 0] < 0.02
    found = module.small_holes(quads, np.c_[at, 0 * at[:, :1]], ~(hole | opening | outside))
    assert found[hole].all() and not found[~hole].any()


def test_what_no_picture_shows_takes_hair_near_the_hair_and_cloth_further_away(merita):
    module, rng = part(merita, "long_hair"), np.random.default_rng(3)
    points = np.c_[rng.uniform(0, 0.2, 8000), rng.uniform(0, 0.05, 8000), np.zeros(8000)]
    hair, stained = points[:, 0] < 0.05, (points[:, 0] > 0.05) & (points[:, 0] < 0.12)
    colours = np.where(hair[:, None], [0.3, 0.2, 0.1], np.where(stained[:, None], [0.6, 0.4, 0.1], [0.1, 0.5, 0.4]))
    sleeve = points[:, 1] > 0.04
    near, fill = module.unseen(points, points[hair], colours[hair], ~hair & ~stained, colours, sleeve * 1.0)
    assert (near[sleeve] == 0).all() and np.allclose(fill[sleeve & stained & (points[:, 0] > 0.06)], [0.1, 0.5, 0.4], atol=0.01)
    points, near, fill = points[~sleeve], near[~sleeve], fill[~sleeve]
    x = points[:, 0]
    assert (near[(x > 0.05) & (x < 0.06)] > 0.9).all() and (near[x > 0.09] == 0).all()
    assert np.allclose(fill[(x > 0.052) & (x < 0.06)], [0.3, 0.2, 0.1], atol=0.03) and np.allclose(fill[(x > 0.09) & (x < 0.12)], [0.1, 0.5, 0.4], atol=0.01)


def test_white_gaps_in_the_paint_of_the_garment_are_found(merita):
    module, rng = part(merita, "long_hair"), np.random.default_rng(4)
    around = lambda c: np.clip(np.array(c) + rng.normal(0, 0.02, (400, 3)), 0, 1)
    colours = np.array([[0.1, 0.5, 0.4], [0.16, 0.42, 0.36], [0.97, 0.96, 0.95]])
    assert np.allclose(module.gaps(around([0.1, 0.45, 0.42]), around([0.97] * 3), colours), [0, 0, 1], atol=0.05)
    assert (module.gaps(around([0.93] * 3), around([0.97] * 3), np.array([[0.95] * 3, [0.8] * 3])) < 0.3).all()  # a white shirt


def test_a_stain_is_repaired_also_where_no_picture_shows_it(merita):
    module = part(merita, "long_hair")
    points = np.c_[np.linspace(0, 0.3, 3000), np.zeros((3000, 2))]
    x = points[:, 0]
    hair, stain = x < 0.05, ((x > 0.06) & (x < 0.08)).astype(float)
    amount, _ = module.ends(points, hair, np.ones(3000, bool), stain, np.zeros((3000, 3)), np.zeros((3000, 3)), np.zeros(3000))
    assert (amount[stain > 0] == 1).all() and (amount[stain == 0] == 0).all()


def test_the_edge_of_the_sheet_of_hair_is_smooth(merita):
    module, rng = part(merita, "long_hair"), np.random.default_rng(5)
    n = 80
    at = np.stack(np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij"), -1).reshape(-1, 2) * 0.001
    k = np.arange(n * n)
    k = k // n * (n + 1) + k % n
    quads = np.stack([k, k + n + 1, k + n + 2, k + 1], 1)
    column = k // (n + 1)
    quads = quads[at[quads].mean(1)[:, 1] < 0.06 + 0.004 * (column // 4 % 2)]  # an edge like a saw
    points = np.c_[at, 0 * at[:, :1]]
    out = module.calm_edge(points, quads, at[:, 0] < 0.05)
    edge = part(merita, "under_hair").border(quads, len(points)) & (at[:, 1] > 0.05)
    left, right = edge & (at[:, 0] > 0.01) & (at[:, 0] < 0.04), at[:, 0] >= 0.05
    assert np.std(out[left, 1]) < 0.4 * np.std(points[left, 1]) and np.allclose(out[right], points[right])
    inside = (at > 0.015).all(1) & (at[:, 1] < 0.045)
    assert np.abs(out - points)[inside].max() < 1e-4


def test_skin_is_no_hair_even_when_the_garment_looks_nothing_like_it(merita):
    module = part(merita, "long_hair")
    # distances of hair, skin, garment and garment with hair painted on it to the colours of hair, garment and skin
    hair, cloth, skin = np.array([[0.02, 0.4, 0.3], [0.3, 0.5, 0.02], [0.4, 0.02, 0.5], [0.05, 0.3, 0.3]]).T
    share, stain = module.like_hair(hair, cloth, skin)
    assert np.allclose(share, [1, 0, 0, 1]) and stain[0] == 1 and stain[2] == 0 and stain[3] == 1


def test_the_colour_of_hair_is_taken_from_deep_inside_it(merita):
    """At its edge the background shines through the strands"""
    module = part(merita, "long_hair")
    mask = np.zeros((300, 300), bool)
    mask[50:250, 50:250] = True
    y, x = np.nonzero(module.deep_inside(mask, 4.0))
    assert y.min() == x.min() == 98 and y.max() == 201
    narrow = np.zeros((300, 300), bool)
    narrow[:, 100:150] = True
    assert 0 < module.deep_inside(narrow, 4.0).sum() < narrow.sum()  # hair that is nowhere that thick


def test_hair_next_to_the_background_does_not_give_its_colour(merita):
    """Measured on portraits: the white shines through up to 14 to 18 mm from the outline"""
    solid = part(merita, "long_hair").solid(np.array([0.0, 2.0, 6.0, 10.0, 18.0, 60.0]))
    assert solid[:3].max() == 0 and solid[3] < 0.3 and solid[4:].min() == 1


def test_hair_that_stands_off_the_garment_stays_hair_down_to_its_end(merita):
    module, rng = part(merita, "long_hair"), np.random.default_rng(5)
    x, y = rng.uniform(0, 0.1, 4000), rng.uniform(0, 0.2, 4000)
    garment = np.arange(4000) < 2000
    points = np.c_[x, y, np.where(garment, 0, np.where(x < 0.05, 0.03, 0.002))]  # the back, and hair before it: one half stands off, the other lies on it
    points[garment & (x < 0.01) & (y < 0.02), 2] = 0.029  # a scrap of it hangs on the end of the hair: that is not where the garment is
    seen = garment & (points[:, 2] < 0.01)
    off = module.stands_off(points, points[:, 2] - 0.02, ~garment, seen)  # the garment itself lies 2 cm below the skin that the height is measured from
    assert (off[~garment & (x < 0.04)] == 1).all() and (off[~garment & (x > 0.06)] < 0.1).all() and (off[garment] == 0).all()
    # the pictures show the hair only in the upper part; what stands off is hair further down too, also beside an arm
    shown = ~garment & (y > 0.1)
    colours = np.tile([0.1, 0.5, 0.4], (4000, 1))
    near, fill = module.unseen(points, points[shown], np.tile([0.3, 0.2, 0.1], (shown.sum(), 1)), garment, colours, np.ones(4000), off)
    low = ~garment & (x < 0.04) & (y < 0.05)
    assert (near[low] == 1).all() and np.allclose(fill[low], [0.3, 0.2, 0.1], atol=0.01)


def test_the_strands_of_the_generated_hair_are_kept_in_another_colour(merita):
    module = part(merita, "long_hair")
    points = np.c_[np.linspace(0, 0.2, 4000), np.zeros((4000, 2))]
    wave = np.exp(0.2 * np.sin(points[:, 0] * 2 * np.pi / 0.004))[:, None]
    old = np.array([0.4, 0.3, 0.12]) * wave
    new = module.strands(np.tile([0.3, 0.18, 0.08], (4000, 1)), old, module.mean_colour(points, old), np.ones(4000))
    assert np.abs(new.mean(0) - [0.3, 0.18, 0.08]).max() < 0.02 and np.corrcoef(new[:, 0], old[:, 0])[0, 1] > 0.95
    assert np.allclose(module.strands(new, old, module.mean_colour(points, old), np.zeros(4000)), new)


def test_a_mane_that_stands_off_the_neck_is_not_painted_as_skin(merita):
    neck, hair, below = np.array([1, 1, 1, 0], bool), np.array([1, 1, 0, 1], bool), np.array([1, 1, 1, 1], bool)
    assert part(merita, "long_hair").on_the_neck(neck, hair, below, np.array([0.055, 0.01, 0.05, 0.0])).tolist() == [False, True, True, False]


def test_hair_that_no_picture_shows_is_not_lighter_than_most_of_it(merita):
    y = np.linspace(0, 0.3, 3000)
    points = np.c_[np.zeros((3000, 1)), y, np.zeros(3000)]
    shown = y > 0.1
    colours = np.where(((y < 0.14) & shown)[:, None], [0.5, 0.4, 0.3], np.tile([0.3, 0.2, 0.1], (3000, 1)))  # the light shines through where the picture ends
    _, fill = part(merita, "long_hair").unseen(points[~shown], points[shown], colours[shown], np.ones((~shown).sum(), bool), colours[~shown], np.zeros((~shown).sum()), 1.0 * np.ones((~shown).sum()))
    assert np.allclose(fill, [0.3, 0.2, 0.1], atol=0.01)


def test_the_generated_hair_shines_like_the_new_one(merita):
    module = part(merita, "long_hair")
    d = {"materials": [{"name": "body", "pbrMetallicRoughness": {"baseColorTexture": {"index": 3}, "roughnessFactor": 0.8}}]}
    faces, hair = np.array([[0, 1, 2], [2, 3, 4], [3, 4, 5]]), np.array([0, 0, 1, 1, 1, 1], bool)
    body, own = module.own_faces(faces, hair)
    assert body.tolist() == [[0, 1, 2]] and own.tolist() == [[2, 3, 4], [3, 4, 5]]
    i = module.hair_material(d, 0)
    assert i == 1 and d["materials"][1]["pbrMetallicRoughness"] == {"baseColorTexture": {"index": 3}, "metallicFactor": 0, "roughnessFactor": 0.9}
    assert d["materials"][1]["extensions"] == {"KHR_materials_specular": {"specularFactor": 0.25}} and d["materials"][0]["pbrMetallicRoughness"]["roughnessFactor"] == 0.8


def test_a_light_patch_in_the_old_paint_is_no_strand(merita):
    fill = np.tile([0.3, 0.18, 0.08], (3, 1))
    old = np.array([[0.4, 0.3, 0.12], [0.9, 0.8, 0.7], [0.02, 0.01, 0.01]])
    new = part(merita, "long_hair").strands(fill, old, np.tile([0.4, 0.3, 0.12], (3, 1)), np.ones(3))
    assert np.allclose(new, fill, atol=0.01)


def test_the_garment_does_not_shine_through_the_new_hair(merita):
    module, rng = part(merita, "long_hair"), np.random.default_rng(6)
    light = rng.uniform(0.4, 1.4, (3000, 1))
    hair, teal = np.array([0.31, 0.17, 0.06]) * light, np.array([0.05, 0.4, 0.37]) * light
    tint = 0.6 * hair + 0.4 * teal
    clean = module.without_cloth(np.r_[hair, tint], hair, teal)
    assert np.abs(clean[:3000] - hair).max() < 0.01  # hair stays as it is
    share = clean[3000:] / clean[3000:].sum(1, keepdims=True)
    assert np.abs(share - np.array([0.31, 0.17, 0.06]) / 0.54).max() < 0.05
    # what was light because of the garment is no lighter than hair usually is, and nothing gets lighter
    assert clean[3000:].sum(1).max() < 0.55 and (clean[3000:].sum(1) <= tint.sum(1) + 1e-6).all() and clean[3000:].sum(1).min() > 0.2
    # a garment that looks like the hair says nothing
    brown = np.clip(hair + rng.normal(0, 0.03, hair.shape), 0, 1)
    assert np.abs(module.without_cloth(brown, brown, np.array([0.3, 0.18, 0.08]) * light) - brown).max() < 0.05
