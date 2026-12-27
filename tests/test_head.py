"""Moving head: the parts that need neither the model files nor a GPU."""
import importlib
import json
import sys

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
    halves = torch.zeros(2, 1024, 1024)
    halves[0, :512], halves[1, 512:] = 1, 1
    assert module._masks([halves] * 4, module.VIEWS)["front"].all(), "two ears can come as two masks"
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
    assert set(crops) == {"front", "right", "left", "back", "figures"}
    assert set(crops["figures"]) == {"front", "right", "left", "back"} and np.array_equal(crops["figures"]["back"], figure()[0])  # the hair step looks at the garment in them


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


def follow(pipeline, monkeypatch, frames, **rest):
    """follow_face with a detector and a fit that read the expression and the gaze straight from the colours of a flat picture."""
    square = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], np.float32)

    def detector(image, near=None):
        size, level, turn = (float(c) for c in image[0, 0])
        if size == 0:  # black: no face. The detector answers all the same, but says how unsure it is
            return {"xy": square * 90 + 50, "sig": np.full(4, 40, np.float32), "exp": np.full(3, 9, np.float32), "rot": np.ones((4, 3), np.float32), "idn": np.full(2, 99.0)}
        rot = np.zeros((4, 3), np.float32)
        rot[2:4, 1] = turn / 100
        return {"xy": square * size, "sig": np.full(4, size / 100, np.float32), "exp": np.full(3, level, np.float32), "rot": rot, "idn": np.array([size, 1.0])}

    seen = {}
    monkeypatch.setattr(pipeline, "fit_clip", lambda clip, *a, **k: seen.update(clip) or {"exp": clip["exp"], "head": None})
    monkeypatch.setattr(pipeline, "fit_tongue", lambda clip, head, expression, *a: expression[:, pipeline.TONGUE])
    monkeypatch.setattr(pipeline, "lid_opening", lambda xy, *a: np.ones((len(xy), 2)))
    monkeypatch.setattr(pipeline, "actor_turns", lambda xy, sigma, identity, models: seen.update(identity=identity) or xy[:, 0].repeat(2, 1)[:, :3].astype("f4"))
    picture = lambda c: np.full((8, 8, 3), c, np.uint8)
    motion, report = pipeline.follow_face([picture(c) for c in frames], "head", detector, "models", **{k: picture(c) for k, c in rest.items()})
    return motion, report, seen


NO_FACE = (0, 0, 0)


def test_frames_without_a_face_are_bridged(merita, monkeypatch):
    pipeline = part(merita, "pipeline")
    frames = [(120, 30, 10)] * 5 + [(120, 30 + 10 * t, 10 + 4 * t) for t in range(1, 6)]
    frames[7] = frames[8] = NO_FACE
    motion, report, _ = follow(pipeline, monkeypatch, frames)
    assert report["frames"] == 10 and report["frames_without_a_face"] == [7, 8]
    assert np.isnan(motion["head"][[7, 8]]).all() and np.isfinite(np.delete(motion["head"], [7, 8], 0)).all(), "no turn of the head is made up"
    assert np.allclose(motion["expression"][:, 0], [0, 0, 0, 0, 0, 10, 20, 30, 40, 50], atol=1e-4)
    assert np.allclose(motion["gaze"][5:, 0, 1], np.arange(1, 6) * 0.04, atol=1e-5)


def test_the_face_rests_while_the_person_has_turned_away(merita, monkeypatch):
    pipeline = part(merita, "pipeline")
    frames = [(120, 30, 10)] * 5 + [(120, 80, 10)] * 60 + [NO_FACE] * 60 + [(120, 80, 10)] * 20
    level = follow(pipeline, monkeypatch, frames)[0]["expression"][:, 0]
    assert np.allclose(level[[64, 125]], 50) and np.allclose(level[85:105], 0) and np.abs(np.diff(level[60:130])).max() < 8


def test_a_clip_that_begins_or_ends_without_a_face(merita, monkeypatch):
    pipeline = part(merita, "pipeline")
    motion, report, _ = follow(pipeline, monkeypatch, [NO_FACE] * 3 + [(120, 30, 10)] * 6 + [(120, 50, 10)] * 4 + [NO_FACE] * 2)
    assert np.allclose(motion["expression"][:, 0], [0] * 9 + [20] * 6)


def test_a_video_that_hardly_shows_a_face_is_refused(merita, monkeypatch):
    with pytest.raises(RuntimeError, match="only 4 of 12 frames"):
        follow(part(merita, "pipeline"), monkeypatch, [(120, 30, 10)] * 4 + [NO_FACE] * 8)


def test_another_face_in_the_background_is_not_taken_for_the_first(merita):
    """while the face is lost for a moment, one of another size elsewhere in the picture is somebody else's"""
    near = part(merita, "pipeline").same_face
    face = np.array([[100, 100], [200, 220]], float)
    assert near(face, face + 30, 1) and not near(face, face * 0.3, 1) and not near(face, face + 400, 1)
    assert near(face, face + 400, 60), "after some seconds it may be anywhere"


def test_face_can_rest_in_a_picture_of_its_own(merita, monkeypatch):
    pipeline = part(merita, "pipeline")
    frames = [(120, 30 + 10 * (t % 2), 10 + t) for t in range(8)]
    motion, report, _ = follow(pipeline, monkeypatch, frames)
    assert np.allclose(motion["expression"][:2, 0], [0, 10]), "without a rest picture the first five frames are rest"
    assert np.allclose(motion["gaze"][:, 0, 1], (np.arange(8) - 2) / 100, atol=1e-6)
    motion, report, seen = follow(pipeline, monkeypatch, frames, rest=(40, 5, 0))
    assert report["frames"] == len(motion["expression"]) == len(motion["gaze"]) == len(motion["head"]) == 8 and report["face_height_px"] == 240
    assert np.allclose(motion["expression"][:2, 0], [25, 35])
    assert np.allclose(motion["gaze"][:, 0, 1], (np.arange(8) + 10) / 100, atol=1e-6)
    assert np.allclose(np.ptp(seen["xy"], axis=1), 240) and np.allclose(seen["sig"], 1.2), "the rest picture may show the face larger or smaller than the video"


def test_a_file_whose_points_and_their_data_differ_in_number_is_not_saved(merita, tmp_path):
    glb = part(merita, "glb_edit")
    write_fixture_glb(tmp_path / "a.glb")
    d, b = glb.load(tmp_path / "a.glb")
    w = glb.Writer(d, b)
    d["meshes"][0]["primitives"][0]["attributes"]["NORMAL"] = w.accessor(np.zeros((3, 3), "f4"), "VEC3", 34962)
    with pytest.raises(ValueError, match="NORMAL"):
        w.save(tmp_path / "b.glb")
    assert not (tmp_path / "b.glb").exists()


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


def test_the_front_picture_decides_between_the_eyes(merita):
    left, right = np.array([0.032, 0, 0.1]), np.array([-0.032, 0, 0.1])
    points = np.array([[0.014, -0.004, 0.108], [-0.014, -0.004, 0.108], [0.055, 0, 0.09], [-0.055, 0, 0.09], [0.018, -0.045, 0.11], [0, -0.03, 0.13]])
    share = part(merita, "face_build").between_eyes(points, left, right)
    assert share[:2].min() > 0.9, "in a side picture the lashes cover the side of the nose"
    assert share[2:].max() < 0.05, "temple, cheek and tip of the nose are left as they are"


def test_what_continues_the_shoulders_in_their_colour_is_garment(merita):
    rng = np.random.default_rng(0)
    x, y = [k.ravel() for k in np.meshgrid(np.linspace(-0.2, 0.2, 81), np.linspace(-0.2, 0.2, 81))]
    V = np.stack((x, y, 0 * x), 1)
    i = np.arange(80 * 81)[np.arange(80 * 81) % 81 < 80]
    F = np.concatenate((np.stack((i, i + 1, i + 81), 1), np.stack((i + 1, i + 82, i + 81), 1)))
    cloth, beard = y < 0, (y > 0.05) & (y < 0.08) & (np.abs(x) < 0.03)  # a beard in the colour of the garment, with bare skin between them
    C = np.where((cloth | beard)[:, None], [0.05, 0.05, 0.06], SKIN) + rng.normal(0, 0.005, (len(V), 3))
    skin = np.array(SKIN) + rng.normal(0, 0.01, (3000, 3))
    # vertices are doubled along a seam of the texture
    twin = np.flatnonzero(y == y[40 * 81 - 1])
    V, C, F2 = np.concatenate((V, V[twin])), np.concatenate((C, C[twin])), F.copy()
    upper = V[F].mean(1)[:, 1] > V[twin[0], 1]
    F2[upper] = np.where(np.isin(F[upper], twin), len(x) + np.searchsorted(twin, F[upper]), F[upper])
    found = part(merita, "face_build").garment_surface(V, F2, C, (V[:, 1] < -0.1) & (np.abs(V[:, 0]) > 0.1), skin)
    assert found[: len(x)][cloth].all() and not found[: len(x)][~cloth].any()
    plain = np.tile(SKIN, (len(V), 1)) + rng.normal(0, 0.01, (len(V), 3))  # shoulders as bare as the neck
    assert not part(merita, "face_build").garment_surface(V, F2, plain, (V[:, 1] < -0.1) & (np.abs(V[:, 0]) > 0.1), skin).any()


def photo_on_a_patch(merita, texture, width=0.98, others=np.zeros((0, 3, 2)), garment=False):
    """a patch of 8 x 8 cm below the face, which takes `width` of the texture; others: triangles of other surfaces in the texture"""
    g = np.linspace(0, 1, 41)
    u, v = [k.ravel() for k in np.meshgrid(g, g)]
    V, UV = np.stack((0.08 * u - 0.04, 0.08 * v - 0.08, 0 * u), 1), np.stack((width * u + 0.01, 0.98 * v + 0.01), 1)
    i = np.arange(40 * 41)[np.arange(40 * 41) % 41 < 40]
    F = np.concatenate((np.stack((i, i + 1, i + 41), 1), np.stack((i + 1, i + 42, i + 41), 1)))
    N = np.tile([0.0, 0, 1], (len(V), 1))
    photo = np.empty((1024, 1024, 3), "f4")
    photo[:] = SKIN
    view = lambda n, X: (np.stack((512 + 8000 * X[:, 0], 512 - 8000 * (X[:, 1] + 0.04)), 1), X[:, 2])
    sample = lambda n, xy, pictures: np.tile(SKIN, (len(xy), 1))
    far = np.array([[9.0, 9, 0], [9.1, 9, 0], [9, 9.1, 0]])
    all_uv = np.concatenate((np.stack((UV[..., 0], 1 - UV[..., 1]), 1)[F], others))
    border = V[V[:, 1] > -0.001]
    return part(merita, "photo_extend").extend(
        texture, V, N, UV, F, -V[:, 1], far, np.array([[0, 1, 2]]), np.zeros((0, 3)), view, lambda n: np.array([0.0, 0, 1]), sample,
        {"front": photo}, {}, np.ones(3), np.array(SKIN), border, np.zeros((len(border), 3)), all_uv, 0.0, (V[:, 1] < -0.02) if garment else None)[0]


def test_the_photo_is_not_continued_onto_the_garment(merita):
    y = 0.08 * ((1 - (np.arange(256) + 0.5) / 256 - 0.01) / 0.98) - 0.08
    texture = np.empty((256, 256, 3), "f4")
    texture[:] = np.where((y < -0.02)[:, None, None], [0.19, 0.12, 0.10], np.array(SKIN) * 0.9)  # a garment in a dark skin hue
    out = photo_on_a_patch(merita, texture, garment=True)
    cloth, skin = (y < -0.024) & (y > -0.078), (y > -0.012) & (y < -0.002)
    assert np.abs(out[cloth][:, 8:-8] - texture[cloth][:, 8:-8]).max() < 0.01
    assert np.abs(out[skin][:, 8:-8] - SKIN).max() < 0.02


def test_the_photo_does_not_run_onto_a_narrow_triangle_beside_it_in_the_texture(merita):
    """a shoe can lie two texels from the neck there"""
    texture = np.empty((256, 256, 3), "f4")
    texture[:] = np.array(SKIN) * 0.9
    texture[:, 157:] = 0.95
    shoe = np.array([[[158.2, 20.3], [158.6, 20.3], [158.4, 120.8]]])
    out = photo_on_a_patch(merita, texture, 0.6, shoe / 256)
    assert np.abs(out[8:200, 20:140] - texture[8:200, 20:140]).max() > 0.03, "the patch itself is painted"
    assert np.array_equal(out[22:118, 157:159], texture[22:118, 157:159])


def test_the_detector_sees_the_picture_on_every_accelerator(merita, tmp_path, monkeypatch):
    asked = {}

    class Compiled:
        class HardwareAccelerator:
            GPU = "gpu"

        class Options:
            def __init__(self, **options):
                asked.update(options)

        class CompiledModel:
            @staticmethod
            def from_file(path, options):
                raise StopIteration

    pytest.importorskip("ai_edge_litert.gpu_options")
    monkeypatch.setattr("ai_edge_litert.compiled_model", Compiled, raising=False)
    monkeypatch.setitem(sys.modules, "ai_edge_litert.compiled_model", Compiled)
    (tmp_path / "metadata.json").write_text(json.dumps(
        {"roi_info": {"roi_size": {"width": 8}, "expansion_factor": 0, "padding_mode": "constant"}, "default_signature": "s"}))
    with pytest.raises(StopIteration):
        part(merita, "gnm")._Model(tmp_path, "gpu")
    assert asked["gpu_options"].enforce_f32, "in half precision the gaze is the same for every picture"


def test_raster_keeps_the_nearest_triangle(merita):
    raster = part(merita, "raster").raster
    square = np.array([[[2, 2], [30, 2], [2, 30]], [[2, 2], [30, 2], [2, 30]]], float)
    face, weights = raster(square, np.array([[0.0] * 3, [1.0] * 3]), 32, 32)
    assert set(np.unique(face)) == {-1, 1}
    assert np.allclose(weights[face >= 0].sum(-1), 1)
    assert face[31, 31] == -1


def test_a_clip_longer_than_the_animation_is_refused(merita, tmp_path, monkeypatch):
    pipeline = part(merita, "pipeline")
    monkeypatch.setattr(pipeline, "animation_clock", lambda glb: (40, 24.0, None))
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
    amount, share, colour, _, report = part(merita, "neck").neck_paint(
        P, C, kind == 0, hair, kind == 2, kind == 1, hair, P[kind == 2], views, np.random.default_rng(0))
    painted, trust = colour(P[patch], share[patch])
    assert (amount[patch] > 0.9).mean() > 0.95 and (trust > 0.9).mean() > 0.95
    assert np.abs(np.median(painted, 0) - SKIN).max() < 0.04
    inside = (kind == 0) & cloth & (P[:, 1] < -0.036)
    assert amount[inside].max() < 0.05, "the garment must stay as it is"
    assert amount[kind != 0].max() == 0
    assert report["repainted"] > patch.sum()


def test_long_hair_that_hangs_before_the_neck_is_not_painted_on_it(merita):
    P, N, C, kind, hair, cloth, patch, views = neck_scene(np.random.default_rng(0))
    name, project, facing, seen, picture, mask, background, scale = views[0]
    picture, mask = picture.copy(), mask.copy()
    picture[512 - 90 : 512 + 90, 512 - 30 : 512 + 30] = HAIR  # a lock 2 cm wide
    mask[512 - 90 : 512 + 90, 512 - 30 : 512 + 30] = True
    behind = patch & (np.abs(P[:, 0]) < 0.008) & (P[:, 1] < 0.025)
    result = {}
    for loose in (False, True):
        amount, share, colour, _, _ = part(merita, "neck").neck_paint(
            P, C, kind == 0, hair, kind == 2, kind == 1, hair, P[kind == 2], [(name, project, facing, seen, picture, mask, background, scale)],
            np.random.default_rng(0), loose=loose)
        painted, trust = colour(P[behind], share[behind])
        assert (amount[behind] > 0.9).mean() > 0.95 and (trust > 0.9).mean() > 0.95
        result[loose] = np.median(painted, 0)
    assert np.abs(result[False] - HAIR).max() < 0.06 and np.abs(result[True] - SKIN).max() < 0.05


def test_the_neck_is_left_alone_without_anything_to_go_by(merita):
    P, N, C, kind, hair, cloth, patch, views = neck_scene(np.random.default_rng(0))
    none = np.zeros(len(P), bool)
    assert part(merita, "neck").neck_paint(P, C, kind == 0, hair, kind == 2, none, hair, P[kind == 2], views, np.random.default_rng(0))[0] is None


def test_shoulders_that_reach_above_the_collar_do_not_make_the_neck_a_garment(merita):
    rng = np.random.default_rng(0)
    P, N, C, kind, hair, cloth, patch, views = neck_scene(rng)
    high = np.flatnonzero(kind == 1)[:600]  # the collar of the model stands higher than the photographed one: the portrait shows skin there
    P[high] = np.stack((rng.uniform(-0.05, 0.05, 600), rng.uniform(-0.028, -0.012, 600), np.full(600, 0.061)), 1)
    amount, share, colour, _, report = part(merita, "neck").neck_paint(
        P, C, kind == 0, hair, kind == 2, kind == 1, hair, P[kind == 2], views, np.random.default_rng(0))
    painted, trust = colour(P[patch], share[patch])
    assert (amount[patch] > 0.9).mean() > 0.95 and (trust > 0.9).mean() > 0.95
    assert np.abs(np.median(painted, 0) - SKIN).max() < 0.04


def test_the_rim_of_a_high_collar_with_the_neck_right_behind_it_stays_a_garment(merita):
    rng = np.random.default_rng(0)
    P, N, C, kind, hair, cloth, patch, views = neck_scene(rng)
    rim = np.flatnonzero((kind == 0) & (P[:, 1] > -0.03) & (P[:, 1] < -0.021))  # 5 to 9 mm above the photographed collar
    rim = rim[: len(rim) // 2]  # the other half is the skin behind it
    P[rim] += N[rim] * 0.0015
    C[rim] = np.clip(np.array(CLOTH) + rng.normal(0, 0.01, (len(rim), 3)), 0, 1)
    amount = part(merita, "neck").neck_paint(
        P, C, kind == 0, hair, kind == 2, kind == 1, hair, P[kind == 2], views, np.random.default_rng(0))[0]
    assert (amount[rim] > 0.3).mean() < 0.02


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
        amount, share, colour, _, report = part(merita, "neck").neck_paint(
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


def test_large_triangles_are_drawn_in_portions(merita):
    import tracemalloc

    raster = importlib.import_module(merita.__name__ + ".moving_head.raster").raster
    tri = np.array([[[0, 0], [600, 600], [600, 590]]], float) + np.arange(40)[:, None, None]  # long slivers: much room around them, little in them
    tracemalloc.start()
    number = raster(tri, np.arange(40)[:, None] * np.ones(3), 700, 700)[0]
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert number[100, 100] >= 0 and number[690, 10] == -1
    assert peak < 6e8


def test_memory_does_not_grow_with_what_is_drawn_over(merita):
    """crumpled surfaces and hair lie in many layers over each other: only the nearest one has to be kept"""
    import tracemalloc

    raster = importlib.import_module(merita.__name__ + ".moving_head.raster").raster
    tri = np.tile(np.array([[-600, -10], [600, -10], [256, 1600]], float), (150, 1, 1))
    tracemalloc.start()
    number = raster(tri, np.arange(150)[:, None] * np.ones(3), 512, 512)[0]
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert (number[200:] == 149).any() and peak < 5e8


def test_the_nearest_triangle_wins_and_of_two_equal_ones_the_later(merita):
    raster = importlib.import_module(merita.__name__ + ".moving_head.raster").raster
    r = np.random.default_rng(0)
    size = np.r_[np.full(300, 6.0), np.full(60, 60.0), np.full(8, 700.0)]
    tri = r.uniform(0, 256, (368, 1, 2)) + r.uniform(-1, 1, (368, 3, 2)) * size[:, None, None]
    z = r.uniform(0, 1, (368, 3))
    tri, z = np.r_[tri, tri[:20]], np.r_[z, z[:20]]
    number, share = raster(tri, z, 256, 256)
    y, x = np.mgrid[:256, :256]
    best, who = np.full((256, 256), -np.inf), np.full((256, 256), -1)
    for i, (t, d) in enumerate(zip(tri, z)):
        a = np.cross(t[1] - t[0], t[2] - t[0]) if t.shape[1] == 3 else (t[1, 0] - t[0, 0]) * (t[2, 1] - t[0, 1]) - (t[1, 1] - t[0, 1]) * (t[2, 0] - t[0, 0])
        b0 = ((t[1, 0] - x) * (t[2, 1] - y) - (t[1, 1] - y) * (t[2, 0] - x)) / a
        b1 = ((t[2, 0] - x) * (t[0, 1] - y) - (t[2, 1] - y) * (t[0, 0] - x)) / a
        b = np.stack((b0, b1, 1 - b0 - b1), -1)
        depth = np.where((b >= -1e-6).all(-1), b @ d, -np.inf)
        k = depth > best + 1e-12
        best[k], who[k] = depth[k], i
    same = (number == who) | (number - 368 == who)
    assert same.mean() > 0.9999 and ((number >= 0) == (who >= 0)).all()
    k = number >= 0
    assert np.allclose((share[k] * z[number[k]]).sum(1), best[k], atol=1e-9)


def test_the_face_eases_into_the_first_frame_of_the_clip(merita):
    """the clip need not begin with a resting face: the frames before it lead there, as they do for the body"""
    timing = importlib.import_module(merita.__name__ + ".moving_head.export_face").timing
    frames, share = timing(286, 35, 251)
    assert (frames[:36] == 0).all() and frames[-1] == 250 and (np.diff(frames[35:]) == 1).all()
    assert share[0] == 0 and (share[35:] == 1).all() and (np.diff(share) >= 0).all() and np.diff(share).max() < 0.1
    frames, share = timing(20, 0, 20)
    assert (share == 1).all() and (frames == np.arange(20)).all()


def test_the_face_goes_to_rest_when_its_clip_ends_before_the_animation(merita):
    timing = importlib.import_module(merita.__name__ + ".moving_head.export_face").timing
    frames, share = timing(200, 35, 100, ease=30)
    assert (frames[134:] == 99).all() and share[134] == 1 and (share[165:] == 0).all() and np.abs(np.diff(share)).max() < 0.1


def test_a_face_clip_of_another_frame_rate_keeps_its_time(merita):
    fit_time = part(merita, "pipeline").fit_time
    at = np.arange(50) / 25
    motion = {"expression": np.repeat(at[:, None], 3, 1).astype("f4"), "gaze": np.tile(at[:, None, None], (1, 2, 3)).astype("f4"), "fps": 25.0}
    out = fit_time(motion, 50.0)
    assert out["expression"].shape == (99, 3) and out["gaze"].shape == (99, 2, 3) and np.allclose(out["expression"][:, 0], np.arange(99) / 50, atol=1e-5)
    same = fit_time({**motion, "fps": 0.0}, 50.0)
    assert same["expression"] is motion["expression"], "without a frame rate it is the motion video itself"
    assert fit_time({k: motion[k] for k in ("expression", "gaze")}, 50.0)["expression"] is motion["expression"]


def test_the_face_clip_starts_with_the_motion(merita):
    """begin: animation frame where the motion video starts, None in files that do not tell"""
    place = part(merita, "pipeline").place_clip
    assert place(251, 286, 35) == (35, 251) and place(251, 286, None) == (35, 251)
    assert place(100, 286, 35) == (35, 100), "a shorter one begins with the motion too"
    assert place(300, 286, 35) == (35, 251), "what is longer than the motion is cut"
    with pytest.raises(ValueError, match="50 frames but the animation only 40"):
        place(50, 40, None)


def test_high_hair_does_not_move_the_window_of_the_head(merita):
    """every measure of the head counts down from its top; a hat or an afro reaches far above it"""
    mesh = importlib.import_module(merita.__name__ + ".moving_head.head_mesh")
    joints = np.array([[0.0, 1.0, 0.0], [0.0, 1.537, 0.03]])
    y = np.linspace(0, 1.75, 400)
    points, bones = np.stack((0 * y, y, 0 * y), 1), np.stack((y > 1.5, 0 * y), 1).astype(int)
    weights = np.repeat([[1.0, 0.0]], 400, 0)
    assert mesh.head_top(points, bones, weights, joints) == 1.75
    tall = np.r_[points, [[0, 1.9, 0], [0, 1.95, 0]]]
    top = mesh.head_top(tall, np.r_[bones, [[1, 0], [1, 0]]], np.r_[weights, [[1, 0], [1, 0]]], joints)
    assert abs(top - (1.537 + mesh.SKULL)) < 1e-9


def test_the_head_bone_is_the_one_that_carries_the_top_of_the_head(merita):
    head_joint = importlib.import_module(merita.__name__ + ".moving_head.export_face").head_joint
    points = np.c_[np.zeros((100, 2)), np.zeros(100)]
    points[:, 1] = np.linspace(1.0, 1.7, 100)
    joints = np.where(points[:, 1:2] > 1.5, [[7, 3]], [[3, 7]])
    weights = np.tile([0.8, 0.2], (100, 1))
    assert head_joint(points, joints, weights) == 7


@pytest.mark.parametrize("count", [1, 3])
def test_a_triangle_as_large_as_the_whole_texture_is_drawn(merita, count):
    raster = importlib.import_module(merita.__name__ + ".moving_head.raster").raster
    tri = np.tile(np.array([[-10, -10], [9000, -10], [-10, 9000]], float), (count, 1, 1))
    number, share = raster(tri, np.arange(count)[:, None] * np.ones(3), 4096, 4096)
    assert (number == count - 1).all() and np.allclose(share.sum(-1), 1)
