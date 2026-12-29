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


def test_hair_that_does_not_reach_the_chest_hangs_from_the_head(merita):
    """A wide hairdo touches the shoulders of the character sheet. The part that took over their bones was pulled out into a spike when the arms moved"""
    hair = part(merita, "under_hair")
    bones = np.zeros((3, 114))
    bones[0, [113, 110]] = 0.7, 0.3  # at the nape: as it was
    bones[1, [113, 74, 105]] = 0.3, 0.5, 0.2  # at the shoulder
    bones[2, 90] = 1
    free = hair.hang_from(bones, 113)
    assert np.allclose(free[0], bones[0]) and np.allclose(free[1:, 113], 1) and np.allclose(free.sum(1), 1)
    assert bones[2, 90] == 1  # the skin below keeps its own
    joints = np.zeros((114, 3))
    joints[[39, 75], 1] = 1.42
    assert [bool(hair.lies_on_the_shoulders(low, joints)) for low in (1.55, 1.38, 1.22)] == [False, False, True]  # short, down to the shoulders, long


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
    for n in (1, 2, 3, 4):  # short hair can follow the head and the neck alone; the file still wants four
        bones, share = four(np.eye(n))
        assert bones.shape == share.shape == (n, 4) and bones.max() < n
        assert np.allclose(share.sum(1), 1) and (bones[np.arange(n), share.argmax(1)] == np.arange(n)).all()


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


def test_a_shirt_in_the_colour_of_the_hair_is_told_from_it_by_the_portraits(merita):
    """black hair on a black shirt: the colour says hair everywhere, the pictures know better, and what no picture sees goes with what is around it"""
    module = part(merita, "long_hair")
    y = np.repeat(np.linspace(1.6, 1.0, 201), 67)
    points = np.c_[np.tile(np.linspace(-0.1, 0.1, 67), 201), y, np.zeros(len(y))]
    shown = (y > 1.35).astype(float)
    seen = np.ones(len(y))
    hidden = np.linalg.norm(points[:, :2] - [0.03, 1.42], axis=1) < 0.012
    seen[hidden] = shown[hidden] = 0
    field = lambda v, mm: np.array([v[np.linalg.norm(points - p, axis=1) < mm * 2.5e-3].mean() for p in points])
    hair = module.below_the_chin(points, shown, seen, np.ones(len(y)), field, 1.5, shown > 0.5)
    assert hair[y > 1.36].all() and not hair[y < 1.34].any()


def test_a_shirt_in_the_colour_of_the_hair_is_no_neck_below_the_collar_either(merita):
    on_the_neck = part(merita, "long_hair").on_the_neck
    yes, no = np.ones(4, bool), np.zeros(4, bool)
    below, dark = np.array([1, 1, 0, 1], bool), np.array([1, 0, 1, 1], bool)
    aside = np.array([0.0, 0.0, 0.0, 0.2])
    assert on_the_neck(yes, no, below, np.zeros(4), aside, dark).tolist() == [True, True, True, False]
    assert on_the_neck(yes, no, below, np.zeros(4), aside, dark, alike=True).tolist() == [False, True, True, False]


def test_a_garment_counts_as_alike_only_when_most_of_it_has_the_colour_of_the_hair(merita):
    alike = part(merita, "long_hair").alike
    y = np.linspace(1.6, 1.0, 6001)
    points, seen = np.c_[0 * y, y, 0 * y], np.ones(len(y))
    shown = (y > 1.35).astype(float)
    assert alike(points, shown, seen, np.ones(len(y)), 1.5)
    assert not alike(points, shown, seen, (y > 1.30).astype(float), 1.5)  # only where the generated hair hangs lower
    assert not alike(points, shown, 0 * seen, np.ones(len(y)), 1.5)  # no picture shows it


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


def test_the_paint_of_the_neck_ends_above_the_eyes(merita):
    """the side pictures show skin where the front picture has the parting, and the neck was painted there as well"""
    share = part(merita, "long_hair").up_to_the_eyes(np.array([1.40, 1.60, 1.625, 1.70]), 1.60)
    assert np.allclose(share[[0, 1, 3]], [1, 1, 0]) and 0 < share[2] < 1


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
    module = part(merita, "long_hair")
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


def test_loose_strands_on_the_neck_belong_to_the_hair(merita):
    module = part(merita, "long_hair")
    picture = np.full((400, 400, 3), [0.85, 0.66, 0.52], "f4") * np.linspace(1, 0.75, 400, dtype="f4")[:, None, None]  # skin with a soft shadow
    hair = np.zeros((400, 400), bool)
    hair[:, :150] = True
    picture[hair] = [0.4, 0.22, 0.1]
    picture[50:350, 200:206] = [0.55, 0.36, 0.2]  # a strand 3 mm wide, and a far one that cannot be told from a fold of the skin
    picture[50:350, 380:386] = [0.55, 0.36, 0.2]
    picture[300:] = [0.05, 0.4, 0.36]  # the garment, with a fold
    picture[340:346, 160:300] *= 0.6
    found = module.loose_strands(picture, hair, 2.0, np.tile([0.8, 0.62, 0.48], (50, 1)))
    assert not found[310:].any() and not module.loose_strands(picture, hair, 2.0, np.zeros((0, 3))).any()
    assert found[60:290, 201:205].all() and not found[:, 230:].any() and not found[:, 160:190].any()


def test_old_hair_that_lies_on_the_painted_neck_is_no_end_of_the_hair(merita):
    module = part(merita, "long_hair")
    hair, below = np.array([1, 1, 1, 1, 0], bool), np.array([1, 1, 1, 0, 1], bool)
    neck, painted, height = np.array([1, 1, 0, 1, 1], bool), np.array([1, 1, 1, 1, 1.0]), np.array([0.002, 0.02, 0.002, 0.002, 0.002])
    points, cloth = np.array([[0, 0, 0], [0.001, 0, 0], [0.002, 0, 0], [0.003, 0, 0], [0.004, 0, 0]]), np.zeros(5, bool)
    assert module.stays(points, hair, below, neck, cloth, painted, height).tolist() == [False, True, True, False, False]
    assert module.stays(points, hair, below, neck, cloth, painted * 0.2, height).tolist() == [True, True, True, False, False]
    assert module.stays(points, hair, below, neck, cloth, None, height).tolist() == [True, True, True, False, False]
    # closer to the garment than to bare skin it lies on the garment
    points, cloth = np.r_[points, [[-0.001, 0, 0]]], np.array([0, 0, 0, 0, 0, 1], bool)
    more = lambda x, last: np.r_[x, [last]]
    assert module.stays(points, more(hair, False), more(below, True), more(neck, False), cloth, more(painted, 0.0), more(height, 0.0)).tolist() == [True, True, True, False, False, False]


def test_a_thin_place_in_the_middle_of_long_hair_is_not_its_rim(merita):
    module = part(merita, "long_hair")
    n = 21
    at = np.arange(n * n).reshape(n, n)
    quads = np.stack((at[:-1, :-1], at[:-1, 1:], at[1:, 1:], at[1:, :-1]), -1).reshape(-1, 4)
    share = np.ones((n, n))
    share[9:12, 9:12] = 0.2  # in the middle
    share[4:7, :5] = 0.2  # goes on to the edge
    share[14:16, 14:16] = 0.2  # in the middle, but above the chin
    where = np.ones((n, n), bool)
    where[13:17, 13:17] = False
    out = module.closed(share.ravel(), quads, where.ravel()).reshape(n, n)
    assert (out[9:12, 9:12] == 1).all() and (out[4:7, :5] == 0.2).all() and (out[14:16, 14:16] == 0.2).all()


def test_spots_on_the_neck_that_no_picture_shows_follow_the_skin_around_them(merita):
    module, rng = part(merita, "long_hair"), np.random.default_rng(3)
    points = np.c_[rng.uniform(-0.04, 0.04, (6000, 2)), np.zeros(6000)]
    skin, cloth = np.array([0.75, 0.58, 0.46]), np.array([0.05, 0.4, 0.36])
    colours = skin * rng.uniform(0.97, 1.03, (6000, 1))
    spot = np.linalg.norm(points[:, :2], axis=1) < 0.01
    colours[spot] = [0.51, 0.45, 0.38]
    worn = points[:, 1] < -0.03
    colours[worn] = cloth
    shadow = points[:, 0] > 0.03
    colours[shadow] *= 0.96
    painted = np.where(spot | worn | shadow, 0.0, 1.0)
    samples = np.tile(skin, (500, 1)) * rng.uniform(0.8, 1.1, (500, 1)), np.tile(cloth, (500, 1)) * rng.uniform(0.8, 1.1, (500, 1))
    may, new = module.even_skin(points, colours, np.ones(6000, bool), painted, *samples)
    much = may * module.spots(colours, new)
    out = colours * (1 - much[:, None]) + new * much[:, None]
    assert np.abs(out[spot] - skin).max() < 0.05
    assert much[worn].max() < 0.01 and much[shadow & ~worn].max() < 0.2 and much[painted > 0.5].max() == 0
    assert module.even_skin(points, colours, np.ones(6000, bool), painted * 0, *samples)[0].max() == 0  # nothing to go by
    # a spot in the texture between the points counts as well
    between = np.flatnonzero(shadow & (points[:, 1] > -0.02) & (points[:, 0] < 0.035))
    assert (may[between] > 0.9).all() and module.spots(np.array([[0.51, 0.45, 0.38]]), new[between[:1]])[0] == 1


def test_the_new_hair_covers_the_generated_ends_that_hang_lower_than_in_the_pictures(merita):
    points = np.array([[0, 1.3, 0], [0, 1.3, 0.01], [0, 1.6, 0], [0, 1.3, 0]])
    shown, distance = np.array([0.0, 0.0, 0.0, 0.9]), np.array([0.001, 0.01, 0.001, 0.01])
    assert part(merita, "long_hair").covers(points, shown, distance, 1.5).tolist() == [1, 0, 0, 0.9]


def test_the_generated_neck_keeps_its_picture_and_takes_only_the_tone_of_the_strips(merita):
    """what the side pictures show of a neck behind long hair ends with a step; the neck must not"""
    x = np.linspace(0, 0.10, 2001)
    ripple = 0.02 * np.sin(x / 0.10 * 2 * np.pi * 20)[:, None]
    old = np.array([0.80, 0.60, 0.50]) + ripple
    new = old * np.where((x > 0.03) & (x < 0.06), 0.80, 0.90)[:, None]  # a darker strip with hard edges
    clean = np.ones(len(x))
    clean[(x > 0.08) & (x < 0.083)] = 0
    new[clean == 0] = (0.1, 0.05, 0.02)  # a spot of hair tells nothing about the tone of the skin

    def blur(v):
        w = np.exp(-0.5 * np.square(np.arange(-900, 901) / 300))
        return np.convolve(v, w, "same") / np.convolve(np.ones(len(v)), w, "same")

    tone = part(merita, "long_hair").whole_neck(old, new, clean, blur)
    out = (old + 0.02) * np.exp(tone) - 0.02
    assert np.abs(np.diff(out - old * (out.mean() / old.mean()), axis=0)).max() < 0.002  # no step
    assert np.abs(out[clean > 0].mean() / new[clean > 0].mean() - 1) < 0.02  # the same tone on the whole
    assert np.corrcoef(np.diff(out[:, 0]), np.diff(old[:, 0]))[0, 1] > 0.95  # its own picture


def test_the_tone_of_the_neck_ends_softly_where_bare_skin_goes_on(merita):
    """a wide collar shows more skin than the neck that the pictures repaint: the new tone ended there in a jagged step"""
    y = np.linspace(-0.10, 0, 201)
    neck = np.stack((0 * y, y, 0 * y), 1)
    skin = np.stack((0 * y, y - 0.1005, 0 * y), 1)
    soft = part(merita, "long_hair").goes_on(neck, skin)
    assert soft[0] < 0.02 and (soft[y > -0.05] == 1).all()  # nothing at the edge, all of it from five centimetres on
    assert np.abs(np.diff(soft)).max() < 0.03
    assert (part(merita, "long_hair").goes_on(neck, skin[:20]) == 1).all()  # a few odd points are no skin
    assert (part(merita, "long_hair").goes_on(neck, skin[:0]) == 1).all()


def test_long_hair_beside_the_neck_is_no_hairline(merita):
    """between the jaw and the ear the side picture shows the hair that hangs before the neck; painted on the skin it became black marks"""
    height = np.array([1.48, 1.52, 1.56, 1.60, 1.56])
    bare = np.array([True, True, True, True, False])
    assert part(merita, "long_hair").only_hangs(bare, height, lobe=1.575).tolist() == [True, True, True, False, False]


def test_dark_skin_apart_from_the_hair_is_no_generated_hair(merita):
    """in the shade below the ear a few points of the neck look like hair and stand off the skin of the head model: they became a patch of hair on the neck"""
    z = np.arange(0, 0.02, 0.002)
    lock = np.stack((0 * z, -z, 0 * z), 1)  # hangs on the hair above it
    neck = np.array([[0.02, -0.01, 0], [0.021, -0.01, 0], [0.03, -0.02, 0]])
    points, hair = np.concatenate((lock, neck)), np.array([[0.0, 0.002, 0]])
    found = part(merita, "long_hair").hangs_on(points, np.ones(len(points), bool), hair)
    assert found[: len(lock)].all() and not found[len(lock) :].any()


def test_a_cap_is_neither_hair_nor_skin(merita):
    rng = np.random.default_rng(0)
    code = part(merita, "neck").code
    of = lambda c, n: code(np.clip(np.array(c) + rng.normal(0, 0.02, (n, 3)), 0, 1))
    skin, hair, cap = of((0.78, 0.56, 0.46), 3000), of((0.60, 0.56, 0.54), 3000), of((0.66, 0.60, 0.44), 3000)
    worn = part(merita, "neck").headwear(np.concatenate((cap, of((0.78, 0.56, 0.46), 500))), skin, hair)
    assert worn is not None
    assert worn(cap).mean() > 0.95 and worn(hair).mean() < 0.02 and worn(skin).mean() < 0.02


def test_a_forehead_and_hair_beside_the_pictured_hair_are_no_headwear(merita):
    rng = np.random.default_rng(0)
    code = part(merita, "neck").code
    of = lambda c, n: code(np.clip(np.array(c) + rng.normal(0, 0.02, (n, 3)), 0, 1))
    skin, hair = of((0.78, 0.56, 0.46), 3000), of((0.60, 0.56, 0.54), 3000)
    headwear = part(merita, "neck").headwear
    assert headwear(of((0.80, 0.58, 0.48), 3000), skin, hair) is None
    assert headwear(np.concatenate((of((0.78, 0.56, 0.46), 2500), of((0.57, 0.53, 0.51), 900))), skin, hair) is None
    assert headwear(of((0.66, 0.60, 0.44), 100), skin, hair) is None  # too little to tell
    shadow = np.concatenate((of((0.78, 0.56, 0.46), 640), of((0.55, 0.38, 0.33), 400)))
    assert headwear(shadow, skin, of((0.10, 0.08, 0.07), 3000)) is None


def test_a_cap_of_nearly_the_colour_of_the_skin_is_found_by_its_size(merita):
    rng = np.random.default_rng(0)
    code = part(merita, "neck").code
    of = lambda c, n: code(np.clip(np.array(c) + rng.normal(0, 0.012, (n, 3)), 0, 1))
    skin, hair, khaki = of((0.72, 0.56, 0.44), 3000), of((0.60, 0.56, 0.54), 3000), (0.67, 0.59, 0.42)
    assert part(merita, "neck").headwear(np.concatenate((of(khaki, 5000), of((0.72, 0.56, 0.44), 4000))), skin, hair) is not None


def test_a_few_skin_samples_in_the_colour_of_the_cap_do_not_hide_it(merita):
    rng = np.random.default_rng(0)
    code = part(merita, "neck").code
    of = lambda c, n: code(np.clip(np.array(c) + rng.normal(0, 0.012, (n, 3)), 0, 1))
    khaki = (0.66, 0.60, 0.44)  # one sample of skin in eighty, as on a measured face under a cap
    skin, hair, cap = np.concatenate((of((0.78, 0.56, 0.46), 3950), of(khaki, 50))), of((0.60, 0.56, 0.54), 4000), of(khaki, 9000)
    worn = part(merita, "neck").headwear(cap, skin, hair)
    assert worn is not None
    assert worn(cap).mean() > 0.95 and worn(hair).mean() < 0.02 and worn(skin[:3950]).mean() < 0.02


def test_a_dark_spot_of_hair_above_a_dark_shirt_is_not_taken_for_the_shirt(merita):
    module, rng = part(merita, "long_hair"), np.random.default_rng(3)
    points = np.c_[rng.uniform(-0.04, 0.04, (12000, 2)), np.zeros(12000)]
    skin, black = np.array([0.75, 0.58, 0.46]), np.array([0.05, 0.05, 0.06])
    colours = np.tile(skin, (12000, 1))
    spot, worn = np.linalg.norm(points[:, :2], axis=1) < 0.006, points[:, 1] < -0.03
    colours[spot | worn] = black
    painted = np.where(spot | worn, 0.0, 1.0)
    shirt = np.c_[rng.uniform(-0.04, 0.04, 3000), rng.uniform(-0.05, -0.04, 3000), np.zeros(3000)]
    samples = np.tile(skin, (500, 1)), np.tile(black, (500, 1))
    may, new = module.even_skin(points, colours, np.ones(12000, bool), painted, *samples, cloth=shirt)
    assert may[spot].min() > 0.9 and np.abs(new[spot] - skin).max() < 0.02
    assert may[worn].max() < 0.01


def test_the_hairline_holds_the_skin_of_the_forehead_but_not_the_brows_and_cheeks(merita):
    module = part(merita, "under_hair")
    x = np.linspace(0, 0.03, 31)
    line = lambda y: np.stack((x, np.full(31, y), 0 * x), 1)
    hair = np.array([[0, y, 0] for y in np.linspace(-0.05, 0.08, 131)])
    forehead, brow, cheek = (module.hairline_holds(line(y), hair, 0.0) for y in (0.06, 0.018, -0.03))
    assert forehead[0] == 1 and (np.diff(forehead) <= 0).all() and forehead[19:].max() == 0
    assert np.abs(np.diff(forehead)).max() < 0.1  # no crease
    assert brow.max() == 0 and cheek.max() == 0


def test_what_stands_clear_of_the_cheek_beside_long_hair_is_a_strand_of_it(merita):
    points = np.array([[0, 0.05, 0], [0, 0.05, 0], [0, 0.05, 0], [0, -0.01, 0]], float)
    off, to_hair = np.array([0.010, 0.002, 0.010, 0.010]), np.array([0.004, 0.004, 0.05, 0.004])
    assert part(merita, "long_hair").beside_the_face(points, off, to_hair, 0.0).tolist() == [True, False, False, False]


def test_long_hair_over_the_temple_is_hair_to_its_edge(merita):
    falls = part(merita, "long_hair").falls
    assert falls(np.array([-0.05, 0.02])).tolist() == [1, 1] and falls(np.array([0.06]))[0] == 0


def test_the_open_edge_of_a_cap_is_joined_to_the_forehead(merita):
    x, y = (a.ravel() for a in np.meshgrid(np.arange(-20, 21) * 0.002, np.arange(-10, 11) * 0.002))
    skin, normals = np.c_[x, y, 0 * x], np.tile([0.0, 0, 1], (len(x), 1))
    points = np.array([[0, 0, 0.005], [0.002, 0, 0.005], [0, 0.002, 0.05]])
    corners, source = part(merita, "neck").up_to_the_head(np.array([[0, 1], [1, 2]]), points, skin, normals)
    assert corners.shape == (4, 3, 3) and np.isclose(corners[..., 2].min(), -0.0015) and set(source.ravel()) == {0, 1}
    assert not len(part(merita, "neck").up_to_the_head(np.zeros((0, 2), int), points, skin, normals)[0])


def test_a_black_shirt_on_the_shoulder_is_not_painted_as_the_neck(merita):
    neck, below = np.ones(5, bool), np.array([1, 1, 1, 1, 0], bool)
    hair, black = np.array([1, 0, 1, 0, 1], bool), np.array([1, 1, 1, 0, 1], bool)
    aside = np.array([0.16, 0.16, 0.05, 0.16, 0.16])  # the shirt counted as hair, the rest of it, hair on the neck, a bare shoulder, hair beside the face
    assert part(merita, "long_hair").on_the_neck(neck, hair, below, np.full(5, 0.01), aside, black).tolist() == [False, False, True, True, True]
