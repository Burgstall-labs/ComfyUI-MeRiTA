"""The lower jaw is one bone that hangs on its joint before the ears: it turns about the joint, and the joint itself slides a little forward and down.
The head model knows no bones. In a wide open mouth, followed from a front picture that does not show the depth, it pulls the chin off the joint,
and the lower teeth stay behind the skin. Here such a chin comes back to where the bone can bring it. Skin within the reach of the bone stays as it was followed.
The lower teeth and the tongue are on the bone in every frame."""

import numpy as np
from scipy.spatial import cKDTree

SLIDE = 0.015  # m, how far the joint slides at most
SLIDE_TURN = 0.0006  # m per degree: it slides as the mouth opens, a jaw that is hardly open is not pushed forward
TURN = 32.0  # degrees, a mouth open as wide as it goes
WAY = np.array([0.0, -0.5, 0.866])  # the joint slides forward and down
DEPTH = 0.3  # a millimetre in depth, which the clip does not show, counts this much against one in the picture
EASE = 8.0  # degrees: the skin of a mouth that is hardly open moves by its muscles and is not corrected
THIN = 0.004  # m, so much flatter a stretched lip can lie on the teeth
LIP_FADE = 0.025  # m, within this distance the skin changes from following the lip to following the chin


def joint(points, ears, size):
    """middle between the two joints of the jaw, in the frame of the head (x to the side, y up, z forward)"""
    e = points[ears]
    return np.array([(e[:, 0].min() + e[:, 0].max()) / 2, np.median(e[:, 1]) + 0.004 * size, np.percentile(e[:, 2], 97) + 0.008 * size])


def carried(move, chin):
    """(N) how much each point goes with the jaw: 0 ... 1. move: (N, 3) of the jaw alone, without brows and lids"""
    way = move[chin].mean(0)
    x = (move @ way) / max(way @ way, 1e-12)
    return np.clip((x - 0.03) / 0.94, 0, 1)


def reach(at, slide_most):
    """at: (T, 2) up and forward of the chin from the joint in its resting place, first row: at rest -> turn (T, degrees) and slide (T) that bring the chin nearest.
    The teeth meet at rest: it does not turn further than that"""
    rest, way, weight = at[0], WAY[1:], np.array([1.0, DEPTH])

    def nearest(turn):
        c, s = np.cos(np.radians(turn)), np.sin(np.radians(turn))
        on = np.stack((rest[0] * c - rest[1] * s, rest[0] * s + rest[1] * c), -1)
        left = at[:, None] - on
        slide = np.clip((left * weight * way).sum(-1) / (way * weight * way).sum(), 0, np.minimum(slide_most, SLIDE_TURN * turn))
        cost = ((left - slide[..., None] * way) ** 2 * weight).sum(-1)
        k = cost.argmin(1)
        rows = np.arange(len(at))
        return np.broadcast_to(turn, cost.shape)[rows, k], slide[rows, k]

    turn = nearest(np.arange(0, TURN + 0.1, 0.2)[None])[0]
    for step in (0.02, 0.002):
        turn, slide = nearest(np.clip(turn[:, None] + np.arange(-12, 13) * step, 0, TURN))
    return turn, slide


def hold(moves, points, groups, share, R, size):
    """moves: (T, N, 3) of every frame; points: (N, 3) at rest; groups: chin, ears, lower_teeth and, where there is one, tongue (N, bool);
    share: from carried; lower_lip may be missing; R, size: from the frame of the head model to that of the character -> moves, how far each chin was brought back (T, m)"""
    X, D = points @ R / size, moves @ R / size
    at = joint(X, groups["ears"], 1.0)
    chin = X[groups["chin"]].mean(0)
    now = chin + D[:, groups["chin"]].mean(1)
    turn, slide = reach(np.r_[chin[None], now][:, 1:] - at[1:], SLIDE)
    turn, slide = turn[1:], slide[1:]
    c, s = np.cos(np.radians(turn)), np.sin(np.radians(turn))
    Q = np.zeros((len(D), 3, 3))
    Q[:, 0, 0], Q[:, 1, 1], Q[:, 1, 2], Q[:, 2, 1], Q[:, 2, 2] = 1, c, -s, s, c
    bone = np.einsum("tab,b->ta", Q, chin - at) + at + slide[:, None] * WAY
    back = bone - now
    back[:, 0] = 0
    x = np.clip(turn / EASE, 0, 1)
    ease = x * x * (3 - 2 * x)
    back *= ease[:, None]
    held = np.linalg.norm(back, axis=1)
    change = back[:, None] * share[None, :, None]
    ride = lambda p: np.einsum("tab,nb->tna", Q, p - at) + at + slide[:, None, None] * WAY
    if groups.get("lower_lip") is not None:  # the clip shows how low it is, but not how far back: there the teeth hold it
        lip = np.flatnonzero(groups["lower_lip"])
        middle = lip[np.abs(X[lip, 0] - chin[0]) < 0.35 * np.abs(X[lip, 0] - chin[0]).max()]
        forward = ease * np.maximum((ride(X[middle]) - X[middle] - D[:, middle])[:, :, 2].mean(1) - THIN, 0)
        near = np.clip(1 - cKDTree(X[lip]).query(X)[0] / LIP_FADE, 0, 1)
        near = (near * near * (3 - 2 * near))[None, :, None]
        change = change * (1 - near) + near * share[None, :, None] * forward[:, None, None] * np.array([0, 0, 1.0])
    teeth = np.flatnonzero(groups["lower_teeth"])
    on_bone = ride(X[teeth]) - X[teeth]
    on_bone[:, :, 0] += (now - chin)[:, None, 0]
    change[:, teeth] = on_bone - D[:, teeth]
    if groups.get("tongue") is not None:  # it lies on the bone
        change[:, groups["tongue"]] = change[:, teeth].mean(1, keepdims=True)
    return moves + (change @ R.T * size).astype(moves.dtype), held * size
