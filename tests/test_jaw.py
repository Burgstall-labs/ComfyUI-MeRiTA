"""The lower jaw hangs on its joint: it turns about it and slides a little, and nothing more."""
import importlib

import numpy as np
import pytest
from scipy.spatial.transform import Rotation as Rn

CHIN, UPPER, TEETH, EARS = slice(0, 9), slice(9, 18), slice(18, 30), slice(30, 40)


@pytest.fixture
def jaw(merita):
    return importlib.import_module(f"{merita.__name__}.moving_head.jaw")


def head():
    r = np.random.default_rng(1)
    around = lambda middle, n, size: np.array(middle) + r.uniform(-size, size, (n, 3))
    ears = around([0, 0, -0.012], 10, 0.001) * [1, 1, 1] + np.c_[np.tile([-0.09, 0.09], 5), np.zeros((10, 2))]
    points = np.r_[around([0, -0.088, 0.078], 9, 0.006), around([0, -0.03, 0.09], 9, 0.006), around([0, -0.045, 0.08], 12, 0.012), ears]
    of = lambda s: np.isin(np.arange(len(points)), np.arange(len(points))[s])
    return points, dict(chin=of(CHIN), lower_teeth=of(TEETH), ears=of(EARS)), of(CHIN) * 1.0



def opened(jaw, degrees, slide):
    """a jaw that turns and slides on its joint, as the module sees the joint"""
    points, groups, share = head()
    at = jaw.joint(points, groups["ears"], 1.0)
    move = (points - at) @ Rn.from_euler("x", degrees, degrees=True).as_matrix().T + at + slide * jaw.WAY - points
    move[UPPER] = 0
    move[EARS] = 0
    return points, groups, share, move


def test_a_jaw_within_its_reach_is_left_alone(jaw):
    points, groups, share, move = opened(jaw, 18, 0.008)
    out, held = jaw.hold(move[None], points, groups, share, np.eye(3), 1.0)
    assert np.allclose(out, move[None], atol=2e-4) and held[0] < 1e-4


@pytest.mark.parametrize("degrees", [3, 6, 10, 15, 20, 26])
def test_the_teeth_are_on_the_bone_however_far_the_mouth_is_open(jaw, degrees):
    points, groups, share, move = opened(jaw, degrees, 0.0004 * degrees)
    true = move[TEETH].copy()
    move[TEETH] *= 0.5  # the head model lets them lag behind
    out = jaw.hold(move[None], points, groups, share, np.eye(3), 1.0)[0][0]
    assert np.abs(out[TEETH] - true).max() < 5e-4


def test_pressed_lips_do_not_push_the_lower_teeth_into_the_upper_ones(jaw):
    """a muscle lifts the skin of the chin, the bone stays where the teeth meet"""
    points, groups, share, _ = opened(jaw, 0, 0)
    move = np.zeros_like(points)
    move[CHIN] = move[TEETH] = [0, 0.005, 0.001]
    out = jaw.hold(move[None], points, groups, share, np.eye(3), 1.0)[0][0]
    assert np.abs(out[TEETH]).max() < 5e-4
    assert np.allclose(out[CHIN], move[CHIN], atol=1e-4)


def test_a_smile_with_the_teeth_together_does_not_part_them(jaw):
    """a smile pulls the skin of the chin a millimetre or two down over a jaw that stays shut"""
    points, groups, share, move = opened(jaw, 0.8, 0)
    out = jaw.hold(move[None], points, groups, share, np.eye(3), 1.0)[0][0]
    assert np.abs(move[TEETH][:, 1]).max() > 0.001 and np.abs(out[TEETH]).max() < 0.55 * np.abs(move[TEETH]).max()
    assert np.allclose(out[CHIN], move[CHIN], atol=1e-4)  # the skin stays as it was followed
    drop = [-jaw.hold(opened(jaw, d, 0)[3][None], points, groups, share, np.eye(3), 1.0)[0][0][TEETH][:, 1].mean() for d in np.arange(0, 6, 0.5)]
    assert (np.diff(drop) >= 0).all() and np.diff(drop).max() < 0.0015  # and nothing jumps while the mouth opens


def test_a_half_open_jaw_is_not_pushed_forward(jaw):
    """the joint slides as the mouth opens: not much at 8 degrees"""
    points, groups, share, move = opened(jaw, 8, 0.015)
    out, held = jaw.hold(move[None], points, groups, share, np.eye(3), 1.0)
    assert held[0] > 0.003 and out[0][TEETH][:, 2].mean() < move[TEETH][:, 2].mean() - 0.003


def test_a_chin_pulled_off_its_joint_comes_back(jaw):
    points, groups, share, move = opened(jaw, 22, 0.030)
    out, held = jaw.hold(move[None], points, groups, share, np.eye(3), 1.0)
    at = jaw.joint(points, groups["ears"], 1.0)
    chin, moved = points[CHIN].mean(0), (points + out[0])[CHIN].mean(0)
    length = np.linalg.norm((chin - at)[1:])
    slides = np.linspace(0, jaw.SLIDE, 200)[:, None] * jaw.WAY
    assert np.abs(np.linalg.norm((moved - at - slides)[:, 1:], axis=1) - length).min() < 2e-4
    assert held[0] > 0.005
    assert (out[0][UPPER] == 0).all() and (out[0][EARS] == 0).all()


def test_the_lower_teeth_go_with_the_chin_in_one_piece(jaw):
    points, groups, share, move = opened(jaw, 22, 0.030)
    move[TEETH] *= 0.6  # they lag behind
    out = jaw.hold(move[None], points, groups, share, np.eye(3), 1.0)[0][0]
    distance = lambda p: np.linalg.norm(p[:, None] - p[None], axis=2)
    both = np.r_[np.arange(40)[TEETH], np.arange(40)[CHIN]]
    after = (points + out)[both]
    assert np.abs(distance(after[:12]) - distance(points[TEETH])).max() < 1e-5
    middle = lambda p: np.linalg.norm(p[:12].mean(0) - p[12:].mean(0))
    assert abs(middle(after) - middle(points[both])) < 1e-3


def test_the_lower_lip_keeps_its_height_and_stays_before_the_teeth(jaw):
    """the clip shows from the front how low the lip is, but not how far back"""
    points, groups, share, move = opened(jaw, 22, 0.030)
    lip = np.array([[x, -0.046, 0.088] for x in np.linspace(-0.015, 0.015, 7)])
    at = jaw.joint(points, groups["ears"], 1.0)
    bone = (lip - at) @ Rn.from_euler("x", 22, degrees=True).as_matrix().T + at + 0.030 * jaw.WAY - lip
    pulled = bone + [0, -0.004, -0.012]  # pulled down by its muscle, and followed much too far back
    points, move, share = np.r_[points, lip], np.r_[move, pulled], np.r_[share, np.ones(7)]
    groups = {k: np.r_[g, np.zeros(7, bool)] for k, g in groups.items()}
    groups["lower_lip"] = np.arange(len(points)) >= 40
    out, held = jaw.hold(move[None], points, groups, share, np.eye(3), 1.0)
    after = points + out[0]
    assert held[0] > 0.005
    assert np.abs(after[40:, 1] - (points + move)[40:, 1]).max() < 1e-3
    rest = points[40:, 2].mean() - points[TEETH][:, 2].max()
    assert after[40:, 2].mean() > after[TEETH][:, 2].max() + rest - jaw.THIN - 0.003
    without = {k: g for k, g in groups.items() if k != "lower_lip"}
    chin = lambda g: jaw.hold(move[None], points, g, share, np.eye(3), 1.0)[0][0][CHIN]
    assert np.allclose(chin(groups), chin(without), atol=1.5e-3)


def test_only_the_lower_face_goes_with_the_jaw(jaw, merita):
    """whatever else moves in an open mouth (brows, lids) stays out of it: the share comes from the pure movement of the jaw"""
    move = np.zeros((5, 3))
    move[0], move[1], move[2] = [0, -0.02, -0.015], [0, -0.01, -0.0075], [0, 0.004, 0.001]
    share = jaw.carried(move, np.arange(5) == 0)
    assert share[0] == 1 and 0.4 < share[1] < 0.6 and (share[2:] == 0).all()
    import inspect
    build = importlib.import_module(f"{merita.__name__}.moving_head.face_build")
    assert "jaw_drop" in inspect.getsource(build.build_face)


def test_the_jaw_moves_without_a_jump(jaw):
    moves = np.stack([opened(jaw, a, a * 0.0013)[3] for a in np.linspace(0, 30, 121)])
    points, groups, share, _ = opened(jaw, 0, 0)
    moves[:, TEETH] *= 0.6
    out, _ = jaw.hold(moves, points, groups, share, np.eye(3), 1.0)
    length = np.linalg.norm((points + out)[:, TEETH].mean(1) - (points + out)[:, CHIN].mean(1), axis=1)
    assert np.abs(np.diff(length)).max() < 4e-4
    step = lambda d, s: np.linalg.norm(np.diff(d[:, s].mean(1), axis=0), axis=1)
    assert step(out, CHIN).max() < 1.5 * step(moves, CHIN).max() and step(out, TEETH).max() < 2 * step(moves, TEETH).max()


def test_a_tilted_and_smaller_head_is_treated_the_same(jaw):
    points, groups, share, move = opened(jaw, 22, 0.030)
    Q, k = Rn.from_euler("xz", [12, 3], degrees=True).as_matrix(), 0.9
    a = jaw.hold(move[None], points, groups, share, np.eye(3), 1.0)[0][0]
    b = jaw.hold(k * move[None] @ Q.T, k * points @ Q.T, groups, share, Q, k)[0][0]
    assert np.allclose(k * a @ Q.T, b, atol=1e-5)


def mouth(jaw):
    """the head of the other tests with a row of lower front teeth and a tongue behind it"""
    points, groups, share = head()
    crowns = np.array([[x, y, 0.0975 - 30 * x * x] for x in np.linspace(-0.014, 0.014, 15) for y in (-0.038, -0.046)])
    tongue = np.array([[x, -0.047, z] for x in np.linspace(-0.008, 0.008, 5) for z in np.linspace(0.05, 0.09, 9)])
    points = np.r_[points, crowns, tongue]
    kind = np.r_[np.zeros(40), np.ones(len(crowns)), np.full(len(tongue), 2)]
    groups = {k: np.r_[g, np.zeros(len(kind) - 40, bool)] for k, g in groups.items()}
    groups["lower_teeth"] |= kind == 1
    groups.update(crowns=kind == 1, tongue=kind == 2)
    at = jaw.joint(points, groups["ears"], 1.0)
    return points, groups, np.r_[share, np.zeros(len(kind) - 40)], at


def swung(jaw, points, at, degrees, slide):
    move = (points - at) @ Rn.from_euler("x", degrees, degrees=True).as_matrix().T + at + slide * jaw.WAY - points
    move[UPPER] = 0
    move[EARS] = 0
    return move


def in_the_jaw(jaw, after, at, degrees, slide):
    """where points are in the jaw, as it rests"""
    return (after - at - slide * jaw.WAY) @ Rn.from_euler("x", degrees, degrees=True).as_matrix() + at


def test_the_tongue_turns_with_the_jaw_and_keeps_its_own_movement(jaw):
    """the head model moves the tongue along a straight line and less far than the bone goes: in a wide open mouth the lower teeth then stand in it"""
    points, groups, share, at = mouth(jaw)
    move = swung(jaw, points, at, 22, 0.012)
    true = move[groups["tongue"]].copy()
    move[groups["tongue"]] = true.mean(0) * 0.8
    out = jaw.hold(move[None], points, groups, share, np.eye(3), 1.0)[0][0]
    assert np.abs(out[groups["tongue"]] - true).max() < 5e-4
    own = np.zeros((1, groups["tongue"].sum(), 3))
    own[0, :, 1] = 0.004  # it rises by itself
    lifted = jaw.hold(move[None], points, groups, share, np.eye(3), 1.0, own)[0][0]
    rest = in_the_jaw(jaw, (points + lifted)[groups["tongue"]], at, 22, 0.012)
    assert np.allclose(rest - points[groups["tongue"]], [0, 0.004, 0], atol=5e-4)


def test_the_tongue_stays_behind_the_lower_front_teeth(jaw):
    """a front picture does not tell how far forward a tongue is: one followed through the teeth onto the lip stays in the mouth"""
    points, groups, share, at = mouth(jaw)
    tongue, crowns = groups["tongue"], groups["crowns"]
    assert jaw.behind(points[tongue], points[crowns], 0.0) == 0
    for degrees in (0, 12, 25):
        move = swung(jaw, points, at, degrees, 0.0004 * degrees)
        own = np.zeros((1, tongue.sum(), 3))
        own[0, :, 2] = 0.012  # through the teeth
        after = points + jaw.hold(move[None], points, groups, share, np.eye(3), 1.0, own)[0][0]
        rest = in_the_jaw(jaw, after, at, degrees, 0.0004 * degrees)
        assert jaw.behind(rest[tongue], rest[crowns], 0.0) < 1e-4
        assert np.ptp(rest[tongue] - points[tongue], axis=0).max() < 1e-4  # in one piece
        own[0, :, 2] = -0.006  # a tongue drawn back is left where it is
        after = points + jaw.hold(move[None], points, groups, share, np.eye(3), 1.0, own)[0][0]
        assert np.allclose(in_the_jaw(jaw, after, at, degrees, 0.0004 * degrees)[tongue] - points[tongue], [0, 0, -0.006], atol=5e-4)


def test_a_tongue_that_is_put_out_comes_out(jaw):
    """a shout moves the tongue at most 15 mm forward, a tongue that is put out comes 19 mm and more: it goes over the teeth as the clip shows it"""
    points, groups, share, at = mouth(jaw)
    tongue = groups["tongue"]
    move = swung(jaw, points, at, 18, 0.007)
    forward = np.arange(0, 0.0301, 0.0005)
    own = np.zeros((len(forward), tongue.sum(), 3))
    own[:, :, 2] = forward[:, None]
    after = points + jaw.hold(np.repeat(move[None], len(forward), 0), points, groups, share, np.eye(3), 1.0, own)[0]
    came = (in_the_jaw(jaw, after, at, 18, 0.007)[:, tongue] - points[tongue]).mean(1)[:, 2]
    assert np.allclose(came[forward >= 0.026], forward[forward >= 0.026], atol=5e-4)
    assert came[forward <= 0.015].max() < 0.008  # up to the teeth, no further
    assert (np.diff(came) > -1e-4).all() and np.diff(came).max() < 0.004  # and there is no jump between the two
    lies = in_the_jaw(jaw, after, at, 18, 0.007)[:, tongue]
    crowns = points[groups["crowns"]]
    at_teeth = np.abs(lies[-1, :, 2] - crowns[:, 2].mean()) < 0.004
    assert at_teeth.any() and lies[-1, at_teeth, 1].min() > crowns[:, 1].max()  # it lies on the teeth, they do not come through it
    root = points[tongue, 2] < 0.052
    assert np.abs(lies[-1, root, 1] - points[tongue][root, 1]).max() < 1e-3  # its root stays where it is
    assert np.abs(lies[forward <= 0.015][:, :, 1] - points[tongue][:, 1]).max() < 1e-4


def test_a_resting_tongue_in_the_teeth_is_seated_behind_them(jaw):
    """the teeth of a character can be further back than those of the head model, the tongue is not"""
    points, groups, share, at = mouth(jaw)
    points[groups["tongue"], 2] += 0.007
    Q, k = Rn.from_euler("xz", [12, 3], degrees=True).as_matrix(), 0.9
    far, way = jaw.seat(k * points @ Q.T, groups, Q, k)
    assert 0.002 * k < far < 0.003 * k  # its corners at 8 mm from the middle are 1.4 mm in the teeth, and it keeps 1 mm from them
    seated = k * points @ Q.T
    seated[groups["tongue"]] += far * way
    assert jaw.seat(seated, groups, Q, k)[0] < 1e-6



def teeth_at_rest(apart=0.0012):
    """two arches of teeth as the head model has them at rest: the front teeth edge to edge, a little apart; x to the side, y up, z forward"""
    angle = np.radians(np.linspace(-80, 80, 17))
    arch = lambda radius, back: np.c_[radius * np.sin(angle), np.zeros(17), back + radius * np.cos(angle)]
    upper = np.r_[arch(0.026, 0.064) + [0, 0.0, 0], arch(0.026, 0.064) + [0, 0.009, 0]]  # edges and necks
    lower = np.r_[arch(0.024, 0.0637) + [0, -apart, 0], arch(0.024, 0.0637) + [0, -apart - 0.008, 0]]
    gum = arch(0.024, 0.0637) + [0, -apart - 0.014, 0]
    points = np.r_[upper, lower, gum]
    kind = np.array(["upper"] * 34 + ["lower"] * 34 + ["gum"] * 17)
    groups = dict(upper_teeth_and_gums=kind == "upper", lower_teeth_and_gums=kind != "upper", teeth=kind != "gum")
    return points, kind, groups


def overlap(points, kind):
    front = np.abs(points[:, 0]) < 0.006
    return points[(kind == "lower") & front, 1].max() - points[(kind == "upper") & front, 1].min()


def test_the_resting_teeth_are_closed(jaw):
    """the head model rests with its front teeth edge to edge and apart: in a smile with the teeth together both rows show whole, with a dark gap between them,
    and in an open mouth the lower teeth stand too low behind the lip. Closed teeth overlap: the lower arch tilts up at its front, about its back teeth"""
    points, kind, groups = teeth_at_rest()
    assert np.isclose(overlap(points, kind), -0.0012)
    move = jaw.bite(points, groups, np.eye(3), 1.0)
    closed = points + move
    assert np.isclose(overlap(closed, kind), jaw.BITE, atol=1e-5)
    assert np.abs(move[kind == "upper"]).max() == 0
    back = (kind == "lower") & (points[:, 1] > -0.002) & (points[:, 2] < points[kind == "lower", 2].min() + 0.004)
    assert back.any() and np.linalg.norm(move[back], axis=1).max() < 0.0008  # the edges of the back teeth already meet
    low = np.flatnonzero(kind != "upper")
    far = lambda p: np.linalg.norm(p[low][:, None] - p[low][None], axis=2)
    assert np.abs(far(closed) - far(points)).max() < 1e-9  # one piece, teeth and gum
    assert np.abs(move[:, 0]).max() < 1e-12
    assert np.abs(jaw.bite(closed, groups, np.eye(3), 1.0)).max() < 1e-9  # teeth that are closed stay
    deep = teeth_at_rest(-0.003)[0]
    assert np.abs(jaw.bite(deep, groups, np.eye(3), 1.0)).max() == 0  # a deeper bite is the character's own
    Q, k = Rn.from_euler("xyz", [10, -15, 5], degrees=True).as_matrix(), 0.8
    assert np.allclose(jaw.bite(k * points @ Q.T, groups, Q, k), k * move @ Q.T, atol=1e-9)
