"""Portraits without the light of their picture, and folds and pores for the skin."""
from importlib import import_module

import numpy as np
import pytest
import trimesh


@pytest.fixture
def light(merita):
    return import_module(f"{merita.__name__}.moving_head.skin_light")


@pytest.fixture
def detail(merita):
    return import_module(f"{merita.__name__}.moving_head.skin_detail")


SKIN = np.array([190, 140, 115.0])


def portrait(shadow=True):
    """a head of skin with dark hair on top and a white gap in it, on white; the right half lies in shadow. -> picture, hair mask, gap, face"""
    y, x = np.mgrid[:256, :256]
    head = ((x - 128) / 70) ** 2 + ((y - 135) / 95) ** 2 < 1
    hair, gap = head & (y < 90), (abs(x - 128) < 6) & (abs(y - 70) < 6)
    picture = np.full((256, 256, 3), 255.0)
    picture[head] = SKIN
    if shadow:
        picture[head & (x > 128)] *= 0.75
    picture[hair] = 30, 20, 15
    picture[gap] = 255
    return picture.round().astype("u1"), hair & ~gap, gap, head & (y > 100)


def base_colour():
    """what the image model makes of it: no shadow, everything lighter, white gaps in the colour of skin"""
    picture, _, gap, _ = portrait(shadow=False)
    plain = np.clip(picture * 1.2, 0, 255)
    plain[gap] = SKIN
    return plain.round().astype("u1")


@pytest.mark.parametrize("masked", (True, False))
def test_the_shadow_goes_and_hair_gaps_and_background_stay(light, masked):
    picture, hair, gap, face = portrait()
    new = light.take_out_light({"front": picture}, {"front": base_colour()}, {}, {"front": hair} if masked else None)["front"].astype(float)
    inside = light.soft(face.astype(float), 3) > 0.99
    left, right = np.arange(256)[None] < 120, np.arange(256)[None] > 136
    one, other = np.median(new[inside & left], 0), np.median(new[inside & right], 0)
    assert np.abs(one - other).max() < 3
    assert picture[inside & right].mean() - 3 < one.mean() < picture[inside & left].mean() + 3  # as light as the portrait, not as the base colours
    middle = light.soft(hair.astype(float), 3) > 0.99
    slack = 2 if masked else 10  # without masks dark hair may get a little lighter: the tied portraits only paint skin
    assert np.abs(new - picture)[middle].max() <= slack and np.abs(new - picture)[gap].max() <= slack and np.abs(new - picture)[:20].max() == 0


def test_a_side_with_brown_curls_takes_its_skin_from_the_front(light):
    front, hair, _, _ = portrait(shadow=False)
    y, x = np.mgrid[:256, :256]
    curls = (front < 250).any(2) & (x > 100) & ~hair
    side = front.copy()
    side[curls] = 120, 85, 66
    new = light.take_out_light({"front": front, "right": side}, {"front": base_colour(), "right": np.where(curls[..., None], side, base_colour())}, {},
                               {"front": hair, "right": hair | curls})["right"].astype(float)
    cheek = (abs(x - 78) < 8) & (abs(y - 140) < 20)
    assert np.abs(np.median(new[cheek], 0) - SKIN).max() < 6


def test_a_portrait_without_skin_stays_as_it_is(light):
    picture = np.full((256, 256, 3), 255, "u1")
    assert np.array_equal(light.take_out_light({"front": picture}, {"front": picture // 2}, {})["front"], picture)


def test_smoothing_keeps_constants_and_takes_out_what_is_fine(detail):
    ball = trimesh.creation.icosphere(4, 0.1)
    points, faces = np.asarray(ball.vertices), np.asarray(ball.faces)
    smooth = detail.smoother(points, faces, 0.012)
    fine = np.random.default_rng(0).normal(size=(len(points), 1))
    assert np.allclose(smooth(np.ones((len(points), 1))), 1) and np.abs(smooth(fine)).mean() < 0.3 * np.abs(fine).mean()
    assert np.abs(smooth(points) - points).max() < 0.005  # the wide form stays


def test_turning_takes_one_direction_to_the_other(detail):
    a, b = (detail.unit(np.random.default_rng(k).normal(size=(50, 3)) + (0, 0, 3)) for k in (1, 2))
    assert np.allclose(detail.turn(a, b, a), b)
    assert np.allclose(np.linalg.norm(detail.turn(a, b, b), axis=1), 1)


def test_the_frames_of_a_normal_map_follow_the_picture(detail):
    """glTF: green points up in the picture, also where the picture is mirrored"""
    points = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0.0]])
    normals, faces = np.tile([0, 0, 1.0], (4, 1)), np.array([[0, 1, 2], [0, 2, 3]])
    uv = np.array([[0, 1], [1, 1], [1, 0], [0, 0.0]])
    for picture, along in ((uv, 1), (np.c_[1 - uv[:, 0], uv[:, 1]], -1)):
        tangent, hand = detail._tangents(points, normals, picture, faces)
        assert np.allclose(tangent, [along, 0, 0])
        assert np.allclose(np.cross(normals, tangent) * hand[:, None], [0, 1, 0])


def test_the_node_hands_on_plain_portraits_and_keeps_the_real_ones(merita, monkeypatch):
    import torch
    pipeline, nodes = import_module(f"{merita.__name__}.moving_head.pipeline"), merita.head_nodes
    monkeypatch.setattr(nodes, "_models", lambda: "models")
    monkeypatch.setattr(pipeline, "plain_portraits", lambda folder, models, portraits, colours, hair=None: {k: colours[k][::2, ::2] for k in portraits})
    picture = lambda value, size=1024: torch.full((1, size, size, 3), value)
    old = {name: np.full((1024, 1024, 3), 51, "u1") for name in nodes.FACE_VIEWS}
    head = {"folder": "x", "portraits": old, "larger": None, "glasses": None}
    new, tied = nodes.MeRiTA_TakeOutLight.execute([head], [picture(0.2)] * 3, [picture(0.4, 2048)] * 3, [picture(0.6, 2048)] * 3, [picture(0.5, 2048)] * 3, [torch.zeros(1, 1024, 1024)] * 3).result
    assert head["portraits"] is old and "skin" not in head  # the cached head of the node before stays
    assert (new["portraits"]["front"] == 102).all() and new["skin"]["portraits"] is old and new["skin"]["normals"]["left"].shape == (2048, 2048, 3)
    assert len(tied) == 3 and tied[0].shape == (1, 1024, 1024, 3) and abs(float(tied[0].mean()) - 0.6) < 1e-3
    with pytest.raises(ValueError, match="front, right, left"):
        nodes.MeRiTA_TakeOutLight.execute([head], [picture(0.2)] * 3, [picture(0.4)] * 2, [picture(0.6)] * 3, [picture(0.5)] * 3, [torch.zeros(1, 1024, 1024)] * 3)
