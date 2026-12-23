"""Moving head: the parts that need neither the model files nor a GPU."""
import importlib
import json

import numpy as np
import pytest
import torch
from glb_fixture import write_fixture_glb

pytest.importorskip("cv2")


def part(merita, name):
    return importlib.import_module(f"{merita.__name__}.moving_head.{name}")


def nodes(merita):
    return importlib.import_module(f"{merita.__name__}.head_nodes")


def figure(height=900, size=(1000, 600), background=(245, 245, 245)):
    view = np.full((*size, 3), background, np.uint8)
    top = (size[0] - height) // 2
    head, middle = height // 8, size[1] // 2
    view[top:top + head, middle - head // 3:middle + head // 3] = (150, 100, 80)
    view[top + head:top + height, middle - height // 8:middle + height // 8] = (40, 60, 120)
    return view, top, middle


def test_missing_model_files_are_named(merita, tmp_path, monkeypatch):
    module = nodes(merita)
    monkeypatch.setattr(module, "MODELS", tmp_path)
    monkeypatch.setattr(module, "find_spec", lambda name: name)
    (tmp_path / "gnm_head.npz").write_bytes(b"x")
    with pytest.raises(FileNotFoundError) as error:
        module._models()
    assert "gnm_openxr_head.npz" in str(error.value) and "model.tflite" in str(error.value)
    assert "gnm_head.npz," not in str(error.value)
    assert module.MeRiTA_FitHead.validate_inputs(device=["gpu"]) == str(error.value), "the run must be refused before it starts"
    monkeypatch.setattr(module, "find_spec", lambda name: None)
    assert "opencv-python-headless and ai-edge-litert" in module._problem()


def test_portraits_and_masks_are_checked(merita):
    module = nodes(merita)
    good = torch.zeros(1, 1024, 1024, 3)
    assert list(module._portraits([good] * 3, module.FACE_VIEWS)) == ["front", "right", "left"]
    with pytest.raises(ValueError, match="front, right, left, got 2"):
        module._portraits([good] * 2, module.FACE_VIEWS)
    with pytest.raises(ValueError, match="right portrait must be 1024 x 1024 pixels, not 512 x 768"):
        module._portraits([good, torch.zeros(1, 768, 512, 3), good], module.FACE_VIEWS)
    assert module._masks([torch.ones(1, 1024, 1024)] * 4, module.VIEWS)["back"].all()
    with pytest.raises(ValueError, match="Expected 4 masks"):
        module._masks([torch.ones(1024, 1024)] * 3, module.VIEWS)
    with pytest.raises(ValueError, match="1024 x 1024"):
        module._masks([torch.ones(512, 512)] * 4, module.VIEWS)


def test_head_crop_is_a_square_around_the_head(merita):
    crop = part(merita, "pipeline").head_crop
    view, top, middle = figure()
    picture, (x, y, side) = crop(view)
    assert picture.shape == (1024, 1024, 3)
    assert abs(x + side / 2 - middle) <= 2 and y < top < y + side / 4
    assert side == pytest.approx(900 * 0.185, abs=3)
    assert picture[512, 512].tolist() != picture[2, 2].tolist()
    with pytest.raises(ValueError, match="No standing figure"):
        crop(np.full((800, 500, 3), 240, np.uint8))


def test_head_crop_near_the_edge_is_filled_with_the_background(merita):
    view, top, _ = figure(height=990)
    picture, (_, y, _) = part(merita, "pipeline").head_crop(view)
    assert y < 0
    assert np.abs(picture[1].astype(int) - 245).max() <= 2


def test_crop_node_gives_three_face_views_and_the_back(merita):
    module = nodes(merita)
    images = [torch.from_numpy(figure()[0].astype(np.float32) / 255)[None] for _ in range(4)]
    views, back, crops = module.MeRiTA_HeadCrops.execute(*images).args
    assert len(views) == 3 and all(v.shape == (1, 1024, 1024, 3) for v in [*views, back])
    assert set(crops) == {"front", "right", "left", "back"}


def test_blinks_are_bridged(merita):
    bridge = part(merita, "pipeline").bridge_blinks
    gaze = np.zeros((9, 2, 3))
    gaze[:, :, 1] = np.arange(9)[:, None] * 0.1
    wild = gaze.copy()
    wild[4] = 2.0
    opening = np.ones(9)
    opening[4] = 0.1
    assert np.allclose(bridge(wild, opening), gaze, atol=1e-6)
    opening[:] = 1
    assert np.array_equal(bridge(wild, opening), wild)
    opening[:3] = 0.1  # closed from the start: the first open frame counts
    assert np.allclose(bridge(gaze, opening)[:3], gaze[3])
    assert np.array_equal(bridge(gaze, np.zeros(9)), gaze)


def test_glb_edit_keeps_what_it_does_not_touch(merita, tmp_path):
    glb = part(merita, "glb_edit")
    source, target = tmp_path / "a.glb", tmp_path / "b.glb"
    write_fixture_glb(source)
    d, b = glb.load(str(source))
    p = d["meshes"][0]["primitives"][0]
    before = {k: glb.accessor(d, b, i).copy() for k, i in {**p["attributes"], "indices": p["indices"]}.items()}
    w = glb.Writer(d, b)
    p["attributes"]["POSITION"] = w.accessor((before["POSITION"] * 2).astype("float32"), "VEC3", 34962, True)
    w.save(str(target))
    raw = target.read_bytes()
    assert raw[:4] == b"glTF" and int.from_bytes(raw[8:12], "little") == len(raw)
    d, b = glb.load(str(target))
    p = d["meshes"][0]["primitives"][0]
    assert np.array_equal(glb.accessor(d, b, p["attributes"]["POSITION"]), before["POSITION"] * 2)
    assert d["accessors"][p["attributes"]["POSITION"]]["max"] == [2, 2, 0]
    for name in ("NORMAL", "TEXCOORD_0"):
        assert np.array_equal(glb.accessor(d, b, p["attributes"][name]), before[name])
    assert json.dumps(d)


def test_raster_keeps_the_nearest_triangle(merita):
    raster = part(merita, "raster").raster
    square = np.array([[[2, 2], [30, 2], [2, 30]], [[2, 2], [30, 2], [2, 30]]], float)
    face, weights = raster(square, np.array([[0.0] * 3, [1.0] * 3]), 32, 32)
    assert set(np.unique(face)) == {-1, 1}
    assert np.allclose(weights[face >= 0].sum(-1), 1)
    assert face[31, 31] == -1


def test_a_clip_longer_than_the_animation_is_refused(merita, tmp_path, monkeypatch):
    pipeline = part(merita, "pipeline")
    monkeypatch.setattr(pipeline, "animation_frames", lambda glb: 40)
    with pytest.raises(ValueError, match="50 frames but the animation only 40"):
        pipeline.make_face(tmp_path, tmp_path / "work", {"expression": np.zeros((50, 383))}, {}, {}, tmp_path, tmp_path / "out.glb")


SKIN, HAIR, CLOTH, PATCH = np.array([[0.70, 0.48, 0.38], [0.20, 0.15, 0.12], [0.15, 0.25, 0.60], [0.45, 0.42, 0.40]])


def neck_scene(rng):
    """A round neck seen from behind: hair above, garment below, a grey patch that does not belong there, shoulders beside it"""
    angle, y = rng.uniform(-1.2, 1.2, 30000), rng.uniform(-0.06, 0.06, 30000)
    P = np.stack((0.06 * np.sin(angle), y, 0.06 * np.cos(angle)), 1)
    N = np.stack((np.sin(angle), 0 * y, np.cos(angle)), 1)
    S = np.stack((rng.uniform(0.11, 0.14, 4000) * rng.choice([-1, 1], 4000), rng.uniform(-0.06, -0.03, 4000), np.full(4000, 0.02)), 1)
    F = np.stack((rng.uniform(-0.02, 0.02, 4000), rng.uniform(0.0, 0.03, 4000), np.full(4000, -0.08)), 1)  # the face, on the far side
    P, N = np.concatenate((P, S, F)), np.concatenate((N, np.tile([0.0, 0, 1], (4000, 1)), np.tile([0.0, 0, -1], (4000, 1))))
    kind = np.repeat([0, 1, 2], (30000, 4000, 4000))
    hair, cloth = (kind == 0) & (P[:, 1] > 0.03), (kind == 1) | (kind == 0) & (P[:, 1] < -0.03)
    C = np.where(hair[:, None], HAIR, np.where(cloth[:, None], CLOTH, SKIN))
    patch = (kind == 0) & ~hair & ~cloth & (np.abs(P[:, 0]) < 0.02) & (P[:, 1] > 0)
    C[patch] = PATCH
    project = lambda X: np.stack((512 + 3000 * X[:, 0], 512 - 3000 * X[:, 1]), 1)
    y, x = np.mgrid[:1024, :1024]
    u, v = (x - 512) / 3000, (512 - y) / 3000
    neck = np.abs(u) < 0.06
    picture = np.ones((1024, 1024, 3), "f4")
    picture[neck & (np.abs(v) <= 0.03)] = SKIN
    picture[neck & (v > 0.03) & (v < 0.06)] = HAIR
    picture[(v < -0.03)] = CLOTH
    mask = neck & (v > 0.03) & (v < 0.06)
    background = picture.min(2) > 0.9
    C = np.clip(C + rng.normal(0, 0.01, C.shape), 0, 1)
    return P, N, C, kind, hair, cloth, patch, [("back", project, N[:, 2], N[:, 2] > 0, picture, mask, background, 3.0)]


def test_the_neck_takes_its_colour_from_the_portrait(merita):
    P, N, C, kind, hair, cloth, patch, views = neck_scene(np.random.default_rng(0))
    amount, share, colour, report = part(merita, "neck").neck_paint(
        P, C, kind == 0, hair, kind == 2, kind == 1, hair, P[kind == 2], views, np.random.default_rng(0))
    painted, trust = colour(P[patch], share[patch])
    assert (amount[patch] > 0.9).mean() > 0.95 and (trust > 0.9).mean() > 0.95
    assert np.abs(np.median(painted, 0) - SKIN).max() < 0.04
    inside = (kind == 0) & cloth & (P[:, 1] < -0.036)
    assert amount[inside].max() < 0.05, "the garment must stay as it is"
    assert amount[kind != 0].max() == 0
    assert report["repainted"] > patch.sum()


def test_the_neck_is_left_alone_without_anything_to_go_by(merita):
    P, N, C, kind, hair, cloth, patch, views = neck_scene(np.random.default_rng(0))
    none = np.zeros(len(P), bool)
    assert part(merita, "neck").neck_paint(P, C, kind == 0, hair, kind == 2, none, hair, P[kind == 2], views, np.random.default_rng(0))[0] is None


def test_shoulders_that_reach_above_the_collar_do_not_make_the_neck_a_garment(merita):
    rng = np.random.default_rng(0)
    P, N, C, kind, hair, cloth, patch, views = neck_scene(rng)
    high = np.flatnonzero(kind == 1)[:600]  # the collar of the model stands higher than the photographed one: the portrait shows skin there
    P[high] = np.stack((rng.uniform(-0.05, 0.05, 600), rng.uniform(-0.028, -0.012, 600), np.full(600, 0.061)), 1)
    amount, share, colour, report = part(merita, "neck").neck_paint(
        P, C, kind == 0, hair, kind == 2, kind == 1, hair, P[kind == 2], views, np.random.default_rng(0))
    painted, trust = colour(P[patch], share[patch])
    assert (amount[patch] > 0.9).mean() > 0.95 and (trust > 0.9).mean() > 0.95
    assert np.abs(np.median(painted, 0) - SKIN).max() < 0.04


def test_hair_that_only_one_portrait_shows_is_not_painted_on_the_neck(merita):
    P, N, C, kind, hair, cloth, patch, views = neck_scene(np.random.default_rng(0))
    name, project, facing, seen, picture, mask, background, px = views[0]
    v = (512 - np.mgrid[:1024, :1024][0]) / 3000
    other, short = picture.copy(), mask & (v > 0.045)
    other[mask & ~short] = SKIN
    split = (kind == 0) & (P[:, 1] > 0.034) & (P[:, 1] < 0.041) & (N[:, 2] > 0.6)
    both = (kind == 0) & (P[:, 1] > 0.05) & (P[:, 1] < 0.056) & (N[:, 2] > 0.6)
    for order in ((0, 1), (1, 0)):
        pair = [views[0], ("right", project, facing, seen, other, short, background, px)]
        amount, share, colour, report = part(merita, "neck").neck_paint(
            P, C, kind == 0, hair, kind == 2, kind == 1, hair, P[kind == 2], [pair[k] for k in order], np.random.default_rng(0))
        assert np.abs(np.median(colour(P[split], share[split])[0], 0) - SKIN).max() < 0.05
        assert np.abs(np.median(colour(P[both], share[both])[0], 0) - HAIR).max() < 0.05
        assert report["hair_only_in_one_view"] > 0


def lock_on_a_forehead(push=4e-3, height=0.8e-3):
    """Flat skin of 60 x 60 mm facing +z with a lock of hair over its right half, and an expression that pushes the skin outwards."""
    g = np.mgrid[-30:31, -30:31].reshape(2, -1).T * 1e-3
    skin = np.c_[g, np.zeros(len(g))]
    hair = np.c_[g, np.full(len(g), height)][g[:, 0] >= 0]
    share = np.clip(hair[:, 0] / 2e-3, 0, 1)  # its first two millimetres are the rim
    targets = np.zeros((2, len(g), 3), "f4")
    targets[0, :, 2], targets[1, :, 2] = push, -push
    weights = np.array([[0, 0], [0.5, 0], [1, 0], [0, 1]], "f4")
    return skin, np.tile([0.0, 0, 1], (len(g), 1)), hair, share, targets, weights


def test_reach_counts_only_outward_motion(merita):
    under = part(merita, "under_hair")
    skin, normals, _, _, targets, weights = lock_on_a_forehead()
    assert np.allclose(under.reach(weights, targets, normals), 4e-3, atol=1e-6)
    assert np.allclose(under.reach(weights[[0, 3]], targets, normals), 0)


def test_only_skin_under_hair_counts_as_covered(merita):
    under = part(merita, "under_hair")
    skin, _, hair, _, _, _ = lock_on_a_forehead()
    c = under.cover(skin, hair)
    assert (c[skin[:, 0] < -3e-3] == 0).all()
    assert (c[skin[:, 0] > 8e-3] == 1).all()
    assert (under.cover(skin, hair + [1.0, 0, 0]) == 0).all()


def test_a_laugh_does_not_come_through_the_hair(merita):
    under = part(merita, "under_hair")
    skin, normals, hair, share, targets, weights = lock_on_a_forehead()
    out = under.reach(weights, targets, normals)
    solid = share > 0.6
    before = skin[:, 2].max() + out.max()
    assert (hair[solid, 2] < before).all()  # the fault: the skin gets further out than the hair
    left = out * (1 - under.cover(skin, hair[solid]))
    tree = under.cKDTree(hair)
    near = tree.query(hair, k=9)[1]
    up, way = under.raise_hair(hair, share, lambda x: x[near].mean(1), skin, normals, left)
    raised = hair + way * up[:, None]
    top = left[under.cKDTree(skin).query(raised * [1, 1, 0])[1]]
    assert (raised[solid, 2] > top[solid]).all()
    assert np.allclose(up[hair[:, 0] > 0.02], 0)  # far from the rim the hair stays where it was
    assert up.max() < 5e-3


def test_covered_expressions_are_calmed_and_visible_ones_kept(merita, tmp_path):
    under, edit = part(merita, "under_hair"), part(merita, "glb_edit")
    write_fixture_glb(tmp_path / "a.glb")
    d, b = edit.load(tmp_path / "a.glb")
    w = edit.Writer(d, b)
    move = np.full((4, 3), 0.002, "f4")
    q = d["meshes"][0]["primitives"][0]
    q["targets"] = [{"POSITION": w.accessor(move, "VEC3", 34962, True)}]
    d["meshes"][0]["name"] = "gnm_face"
    node = next(i for i, n in enumerate(d["nodes"]) if n.get("mesh") == 0)
    time, value = w.accessor(np.array([0, 1], "f4"), "SCALAR"), w.accessor(np.array([0, 1], "f4"), "SCALAR")
    d["animations"] = [{"samplers": [{"input": time, "output": value}], "channels": [{"sampler": 0, "target": {"node": node, "path": "weights"}}]}]
    skin, weights = under.moving_skin(d, b)
    assert weights.tolist() == [[0], [1]]
    assert under.calm(d, b, w, skin, [np.array([0, 0.25, 1, 1])]) == 2
    now = edit.accessor(d, b, q["targets"][0]["POSITION"])
    assert np.allclose(now, move * np.array([1, 0.75, 0, 0])[:, None])
    d["meshes"][0]["name"] = "body"
    assert under.moving_skin(d, b) is None
