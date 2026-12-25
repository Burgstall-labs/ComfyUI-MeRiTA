"""The gum line of the teeth."""
import importlib

import numpy as np


def test_no_upper_tooth_is_longer_than_the_central_ones(merita):
    gumline = importlib.import_module(f"{merita.__name__}.moving_head.gumline")
    tooth = lambda x, crown: dict(c=np.array([x, 0, 0]), tip=0.010, co=[np.array([0.010 + crown, 0, 0.001]), np.array([0.011 + crown, 0, 0.002])])
    teeth = [tooth(x, c) for x, c in ((-0.018, 0.0105), (-0.011, 0.0075), (-0.004, 0.008), (0.004, 0.009), (0.011, 0.007), (0.018, 0.008))]
    gumline.even(teeth, 1)
    assert np.allclose([t["co"][0][0] - t["tip"] for t in teeth], [0.0085, 0.0075, 0.008, 0.0085, 0.007, 0.008])
    assert np.allclose(teeth[0]["co"][1], [0.0195, 0, 0.002])


def lip_and_gum():
    """front of a mouth: nose, skin down to the edge of the upper lip, the lip's wet inside, lower lip and chin; x to the side, y up, z forward"""
    xs = np.linspace(-0.03, 0.03, 25)
    rows = [("nose", 0.022, 0.0), ("skin", 0.015, 0.0), ("skin", 0.008, 0.0), ("lip", 0.004, 0.0), ("lip", 0.0, 0.0), ("inside", 0.003, -0.004), ("inside", 0.012, -0.008), ("lower", -0.001, 0.0), ("chin", -0.02, 0.0)]
    points = np.array([[x, y, z] for _, y, z in rows for x in xs])
    kind = np.array([k for k, _, _ in rows for _ in xs])
    groups = dict(upper_lip=np.isin(kind, ("lip", "inside")), lower_lip=kind == "lower", mouth_sock=kind == "inside", skin_exterior=kind != "inside", nose_region=kind == "nose")
    return points, kind, groups


def test_a_raised_upper_lip_does_not_bare_the_gum(merita):
    """the lip of the clip rises as far as the teeth of the person in the clip are long"""
    gumline = importlib.import_module(f"{merita.__name__}.moving_head.gumline")
    points, kind, groups = lip_and_gum()
    gum = np.array([0.0, 0.0075, -0.003])  # the crowns end 7.5 mm above the resting edge of the lip
    rise = np.array([0.003, 0.0075, 0.0095, 0.012, 0.014])
    moves = np.zeros((len(rise), len(points), 3))
    moves[:, np.isin(kind, ("lip", "inside")), 1] = rise[:, None]
    moves[:, kind == "skin", 1] = rise[:, None] * 0.5
    out, lowered = gumline.cover(moves.copy(), points, groups, gum, np.eye(3), 1.0)
    edge = (points + out)[:, (kind == "lip") & (np.abs(points[:, 0]) < 0.007)][:, :, 1].min(1)
    assert np.allclose(edge[:3], rise[:3], atol=1e-6) and (lowered[:3] == 0).all()  # up to 2 mm of gum: as followed
    assert np.allclose(edge[3:], gum[1] + gumline.GUM, atol=1e-5)
    assert np.allclose(lowered[3:], rise[3:] - 0.0095, atol=1e-6)
    assert np.abs(out - moves)[:, np.isin(kind, ("nose", "lower", "chin"))].max() == 0
    corner = np.abs(points[:, 0]) > 0.0275
    assert np.abs(out - moves)[:, corner].max() == 0
    back = (kind == "inside") & (points[:, 1] > 0.01)  # the gum behind the lip is not a part of it
    assert np.abs(out - moves)[:, back].max() == 0
    skin = (kind == "skin") & (np.abs(points[:, 0]) < 0.007)
    drop = (moves - out)[4, skin, 1]
    assert (drop > 0).all() and (drop < lowered[4]).all()  # the skin under the nose gives way, less than the edge


def test_a_tilted_and_smaller_head_keeps_the_same_lip(merita):
    gumline = importlib.import_module(f"{merita.__name__}.moving_head.gumline")
    from scipy.spatial.transform import Rotation as Rn
    points, kind, groups = lip_and_gum()
    gum = np.array([0.0, 0.0075, -0.003])
    moves = np.zeros((1, len(points), 3))
    moves[:, np.isin(kind, ("lip", "inside")), 1] = 0.013
    Q, k = Rn.from_euler("xz", [12, 3], degrees=True).as_matrix(), 0.9
    a = gumline.cover(moves.copy(), points, groups, gum, np.eye(3), 1.0)[0][0]
    b = gumline.cover(k * moves @ Q.T, k * points @ Q.T, groups, k * gum @ Q.T, Q, k)[0][0]
    assert np.allclose(k * a @ Q.T, b, atol=1e-6)


def lips_before_teeth():
    """a lip as a sheet of skin 8 mm before a wall of upper teeth, its wet inside 5 mm before it; lower teeth further down"""
    grid = lambda xs, ys, z: np.array([[x, y, z] for y in ys for x in xs])
    xs = np.linspace(-0.03, 0.03, 31)
    parts = [("teeth", grid(np.linspace(-0.02, 0.02, 21), np.linspace(-0.005, 0.005, 6), 0.0)), ("skin", grid(xs, np.linspace(-0.015, 0.015, 16), 0.008))]
    parts += [("inside", grid(xs, np.linspace(-0.006, 0.006, 7), 0.005)), ("lower", grid(np.linspace(-0.02, 0.02, 21), np.linspace(-0.03, -0.022, 5), 0.0))]
    points = np.concatenate([p for _, p in parts])
    kind = np.array([k for k, p in parts for _ in p])
    lip = ((kind == "skin") & (np.abs(points[:, 1]) < 0.008)) | (kind == "inside")
    groups = dict(upper_lip=lip, lower_lip=np.zeros(len(kind), bool), mouth_sock=kind == "inside", skin_exterior=kind == "skin")
    groups.update(upper_teeth_and_gums=kind == "teeth", lower_teeth_and_gums=kind == "lower")
    return points, kind, groups


def test_a_lip_that_is_pulled_back_lies_on_the_teeth(merita):
    """the clip does not show how far back a lip is: followed alone, a stretched lip goes into the teeth, and these had to stand far behind it"""
    gumline = importlib.import_module(f"{merita.__name__}.moving_head.gumline")
    points, kind, groups = lips_before_teeth()
    skin, middle = kind == "skin", (np.abs(points[:, 0]) < 0.005) & (np.abs(points[:, 1]) < 0.003)
    moves = np.zeros((4, len(points), 3))
    moves[1, skin & middle, 2] = -0.009  # into the teeth
    moves[2, skin, 2] = -0.004  # thinner, still before them
    moves[3, kind == "lower", 1:] = 0.022, 0.012  # the lower teeth come up and forward through the lip
    out = np.concatenate([gumline.on_teeth(m[None].copy(), points, groups, 1.0) for m in moves])
    assert np.abs(out - moves)[[0, 2]].max() == 0
    assert np.abs(out - moves)[..., :2].max() == 0 and (out - moves).min() >= 0  # a lip only comes forward
    assert np.abs(out - moves)[:, ~(skin | (kind == "inside"))].max() == 0  # the teeth stay
    for t, teeth in ((1, "teeth"), (3, "lower")):
        now = points + out[t]
        over = skin & (np.abs(now[:, 0]) <= 0.02) & (np.abs(now[:, 1] - now[kind == teeth, 1].mean()) <= 0.005)
        assert (now[over, 2] - now[kind == teeth, 2].max() >= gumline.LIP - 1e-9).all()
    came = (out - moves)[1, :, 2]
    assert came.max() <= 0.009 - 0.008 + gumline.LIP + 1e-9  # no further than needed
    assert came[skin & (np.abs(points[:, 0]) > 0.028)].max() < 0.1 * came.max()  # the cheeks stay
    near = skin & (np.abs(points[:, 1]) < 0.001)
    assert np.abs(np.diff(came[near][np.argsort(points[near, 0])])).max() < 0.0006  # evenly along the lip
    assert came[(kind == "inside") & middle].min() > 0.9 * came.max()  # the inside of the lip comes with it


def test_a_lip_comes_onto_the_teeth_without_a_jump(merita):
    """what one frame needs the frames beside it begin"""
    gumline = importlib.import_module(f"{merita.__name__}.moving_head.gumline")
    points, kind, groups = lips_before_teeth()
    moves = np.zeros((9, len(points), 3))
    moves[4, (kind == "skin") & (np.abs(points[:, 0]) < 0.005), 2] = -0.009
    came = (gumline.on_teeth(moves.copy(), points, groups, 1.0) - moves)[:, :, 2].max(1)
    assert came[4] >= 0.002 - 1e-9 and came[[3, 5]].min() > 0.0005 and came[[0, 1, 7, 8]].max() == 0


def test_a_smaller_character_gets_the_same_lip(merita):
    gumline = importlib.import_module(f"{merita.__name__}.moving_head.gumline")
    points, kind, groups = lips_before_teeth()
    moves = np.zeros((1, len(points), 3))
    moves[0, (kind == "skin") & (np.abs(points[:, 0]) < 0.005) & (np.abs(points[:, 1]) < 0.003), 2] = -0.009
    assert np.allclose(gumline.on_teeth(0.7 * moves, 0.7 * points, groups, 0.7), 0.7 * gumline.on_teeth(moves.copy(), points, groups, 1.0), atol=1e-9)
