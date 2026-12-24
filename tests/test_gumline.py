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
