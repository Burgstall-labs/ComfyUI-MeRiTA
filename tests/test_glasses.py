"""Glasses are found, taken off the pictures and put back as a stiff part of their own."""
import importlib
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch
from rig_fixture import _write


def part(merita, name):
    return importlib.import_module(f"{merita.__name__}.moving_head.{name}")


def pictures():
    """A face of noise in skin colour with and without a black frame -> (with, without, mask, frame)"""
    rng = np.random.default_rng(0)
    skin = np.clip(np.array([205, 160, 135]) + cv2.GaussianBlur(rng.normal(0, 60, (1024, 1024, 3)), (0, 0), 6) * 2, 0, 255).astype("u1")
    worn, frame, inside = skin.copy(), np.zeros((1024, 1024), "u1"), np.zeros((1024, 1024), "u1")
    for x in (380, 640):
        cv2.ellipse(frame, (x, 450), (105, 75), 0, 0, 360, 1, 16)
        cv2.ellipse(inside, (x, 450), (105, 75), 0, 0, 360, 1, -1)
    cv2.line(frame, (485, 440), (535, 440), 1, 16)
    worn[frame > 0] = (15, 15, 20)
    return worn, skin, (frame | inside) > 0, frame > 0


def test_glasses_are_told_from_eyes(merita):
    module = part(merita, "glasses")
    mask, none = pictures()[2], np.zeros((1024, 1024), bool)
    side = none.copy()
    side[430:470, 300:700] = True
    eyes = none.copy()
    eyes[440:460, 350:400] = eyes[440:460, 620:670] = True
    assert module.worn({"front": mask, "right": side, "left": none})
    assert not module.worn({"front": eyes, "right": none, "left": none})
    assert not module.worn({"front": none, "right": side, "left": side})


def test_the_portrait_without_glasses_changes_only_where_they_were(merita):
    module = part(merita, "glasses")
    worn, skin, mask, _ = pictures()
    beside = cv2.distanceTransform((~mask).astype("u1"), cv2.DIST_L2, 5)
    worn = (worn * np.where((beside > 0) & (beside < 16), 0.8, 1)[..., None]).astype("u1")  # they throw a shadow
    darker = (skin * 0.85).astype("u1")  # the second picture came out in another tone and a little aside
    aside = cv2.warpAffine(darker, np.float32([[1, 0, 3], [0, 1, -2]]), (1024, 1024), borderMode=cv2.BORDER_REPLICATE)
    clean, _ = module.without_glasses(worn, aside, mask)
    far, shadow = beside > 46, (beside > 0) & (beside < 16)
    assert np.abs(clean[far].astype(int) - worn[far]).max() <= 1
    assert np.abs(clean[mask].astype(int) - skin[mask]).mean() < 6 and np.abs(clean[shadow].astype(int) - skin[shadow]).mean() < 6


def test_frame_and_lenses_are_told_apart(merita):
    module = part(merita, "glasses")
    worn, skin, mask, frame = pictures()
    found, lenses = module.frame_and_lenses(worn, skin, mask, 4.0)
    assert (found & frame).sum() > 0.95 * frame.sum() and (found & ~frame).sum() < 0.1 * frame.sum()
    assert lenses[450, 380] and lenses[450, 640] and not (lenses & frame).sum() > 0.05 * frame.sum()


def test_the_eyes_behind_dark_lenses_do_not_become_holes(merita):
    """Sunglasses differ from the bare face everywhere but at its dark eyes"""
    module = part(merita, "glasses")
    worn, skin, mask, frame = pictures()
    for x in (380, 640):
        cv2.ellipse(skin, (x, 450), (40, 16), 0, 0, 360, (45, 35, 30), -1)
    glass = mask & ~frame
    worn[glass] = (skin[glass] * 0.14 + [22, 12, 8]).astype("u1")
    found, lenses = module.frame_and_lenses(worn, skin, mask, 4.0)
    assert not lenses.any() and (found == mask).all()


def test_a_bar_is_closed_and_as_thick_as_asked(merita):
    module = part(merita, "glasses")
    view = SimpleNamespace(px=4.0, mm=0.001, axes=np.eye(3), place=lambda xy, z: np.c_[xy[:, 0] / 4000, -xy[:, 1] / 4000, z])
    mask = np.zeros((1024, 1024), bool)
    mask[400:440, 300:700] = True
    points, normals, faces, _ = module.bar(view, mask, lambda xy: np.zeros(len(xy)), 3.0)
    edges = np.sort(np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]])), 1)
    assert (np.unique(edges, axis=0, return_counts=True)[1] == 2).all()
    assert np.isclose(np.ptp(points[:, 2]), 0.003, atol=1e-5) and np.isclose(np.ptp(points[:, 0]), 0.1, atol=3e-4)
    a, b, c = (points[faces[:, k]] for k in range(3))
    assert np.einsum("ij,ij->i", a, np.cross(b, c)).sum() > 0, "its outside looks outwards"
    front = points[:, 2] > 0.00149
    assert (normals[front, 2] > 0.95).all()


def test_rising_cheeks_stay_behind_the_lower_edge(merita):
    """A laugh lifts the cheeks by some millimetres into the lower rim"""
    module = part(merita, "glasses")
    down = np.linspace(0, 1, 101)
    need = np.where(down > 0.7, (down - 0.7) * 10, -2.0)  # 3 mm at the lower edge
    out = module.lean(down, need, 7)
    assert 2.7 < out < 3.3 and (need - out * down)[down > 0.4].max() < 0.1
    assert module.lean(down, np.full(101, -1.0), 7) == 0 and module.lean(down, need * 9, 7) == 7
    assert module.lean(down, np.full(101, np.nan), 7) == 0


def test_the_new_glasses_hang_on_the_head_bone_alone(merita, tmp_path, monkeypatch):
    module, edit = part(merita, "glasses"), part(merita, "glb_edit")
    source = str(tmp_path / "in.glb")
    _write(source, 0.04, textured=True)
    mask = np.zeros((1024, 1024), bool)
    mask[400:440, 300:700] = True
    points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], float)
    up, one = np.tile([0, 0, 1.0], (3, 1)), np.array([[0, 1, 2]])
    monkeypatch.setattr(module, "build", lambda *_: ([("front", points, up, one, points[:, :2] * 100 + 350, mask)], [(points, up, one)], np.array([0.9, 0.9, 0.9]), {}))
    report = module.put_on(source, None, None, None, {"portraits": {"front": np.full((1024, 1024, 3), 9, "u1")}}, None, str(tmp_path / "out.glb"))
    d, b = edit.load(str(tmp_path / "out.glb"))
    glasses = next(m for m in d["meshes"] if m.get("name") == "glasses")
    joint = set()
    for p in glasses["primitives"]:
        weights, joints = edit.accessor(d, b, p["attributes"]["WEIGHTS_0"]), edit.accessor(d, b, p["attributes"]["JOINTS_0"])
        assert np.allclose(weights, [1, 0, 0, 0])
        joint |= set(joints[:, 0].tolist())
    assert len(joint) == 1 and report["lens_lets_through"] == 0.9
    look = d["materials"][glasses["primitives"][1]["material"]]
    assert look["alphaMode"] == "BLEND" and np.isclose(look["pbrMetallicRoughness"]["baseColorFactor"][3], 0.1)
    node = next(i for i, n in enumerate(d["nodes"]) if n.get("name") == "glasses")
    assert d["nodes"][node]["skin"] == 0 and (any(node in s["nodes"] for s in d["scenes"]) or any(node in n.get("children", []) for n in d["nodes"]))


def test_without_glasses_nothing_is_changed_or_made(merita):
    node = importlib.import_module(f"{merita.__name__}.head_nodes").MeRiTA_TakeOffGlasses
    photos, empty = [torch.rand(1, 1024, 1024, 3) for _ in range(3)], [torch.zeros(1, 1024, 1024)] * 3
    assert node.check_lazy_status(photos, empty, (None,)) == []
    portraits, glasses = node.execute(photos, empty).result
    assert portraits is photos and glasses is None


def test_long_hair_and_glasses_have_six_pictures(merita):
    node = importlib.import_module(f"{merita.__name__}.head_nodes").MeRiTA_TakeOffGlasses
    worn, skin, mask, _ = pictures()
    tensor = lambda x: torch.from_numpy(x.astype("f4") / 255)[None]
    side = np.zeros_like(mask)
    side[430:470, 300:700] = True
    photos, masks = [tensor(worn)] * 6, [torch.from_numpy(m.astype("f4"))[None] for m in (mask, side, side) * 2]
    assert node.check_lazy_status(photos, masks, (None,)) == ["bare_portraits"]
    assert node.check_lazy_status(photos, masks, [tensor(skin)] * 6) == []
    portraits, glasses = node.execute(photos, masks, [tensor(skin)] * 6).result
    assert len(portraits) == 6 and set(glasses["portraits"]) == {"front", "right", "left"}
    assert all(abs(float(p[0, 450, 275, 0]) - float(tensor(skin)[0, 450, 275, 0])) < 0.1 for p in (portraits[0], portraits[3]))
    with pytest.raises(ValueError, match="without glasses"):
        node.execute(photos, masks)
