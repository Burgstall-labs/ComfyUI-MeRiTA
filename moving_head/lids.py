"""The lids of the clip are those of another person. The head model carries their movement over in millimetres: on eyes that are less open than the
actor's, a squint through which the actor still looks shuts the eye, and on eyes that are more open a blink leaves a line of the eye. Here an eye is as
far open as the actor's as a share of what it is open at rest, each eye by itself. What counts is what is seen of the eye from the front."""

import numpy as np
from scipy.spatial import cKDTree

EYES = "left_eye", "right_eye"
APART = 0.2  # share of the resting opening that the marks of the detector stay apart on shut lids
TRUE = 0.2  # so much further apart they show how far the eye is open: a squint is not taken for less than it is
BLINK = 8  # frames: lids that come down and go up again within these were shut in between
SHUT = 0.05  # share of the resting opening: less than this is shut
OVER = 0.001  # m that the upper lid reaches over the lower one when the eye is shut
ROUND = 0.0004  # m more is seen of an eye than its points say: between them the edge of a lid is an arch


def sides(template, groups):
    """for each eye, in every millimetre across its middle: the points of the skin from the edge of the upper lid up and from the edge of the lower lid down;
    template: (N, 3), x to the side, y up"""
    out = []
    for eye in EYES:
        centre = template[groups[eye] & groups["irises"]].mean(0)
        off = template - centre
        skin = np.flatnonzero(groups["skin_exterior"] & (np.abs(off[:, 0]) < 0.0045) & (np.abs(off[:, 1]) < 0.012) & (off[:, 2] > -0.004))
        edge = skin[cKDTree(template[groups[eye]]).query(template[skin])[0] < 0.0012] if len(skin) else skin  # the edges lie on the eyeball
        columns = []
        for x in np.arange(-3, 4) * 0.001:
            here, rim = (a[np.abs(off[a, 0] - x) < 0.001] for a in (skin, edge))
            upper, lower = rim[off[rim, 1] > 0], rim[off[rim, 1] <= 0]
            if len(upper) and len(lower):
                columns.append((here[off[here, 1] >= off[upper, 1].min()], here[off[here, 1] <= off[lower, 1].max()]))
        out.append(columns)
    return out


def opening(points, columns):
    """(...) how far one eye is seen open from the front, less than nothing when a lid hangs over the other; points: (..., N, 3), y up"""
    return np.mean([points[..., upper, 1].min(-1) - points[..., lower, 1].max(-1) for upper, lower in columns], 0)


def read(marks):
    """marks: (T, 2) how far the marks on the lids of the actor are apart, 1 = as at rest -> how far the eyes are open. On shut lids the marks do not come together"""
    marks = np.asarray(marks, float)
    out = marks - APART * np.clip((APART + TRUE - marks) / TRUE, 0, 1)
    for eye in range(2):
        low = np.flatnonzero(np.diff(np.r_[0, marks[:, eye] < 0.7, 0]))
        for a, b in low.reshape(-1, 2):
            down = marks[a:b, eye]
            if b - a <= BLINK and down.min() < 0.5 and a > 0 and b < len(out):  # the lids of a blink do meet, at whatever the marks read there
                out[a:b, eye] = np.minimum(out[a:b, eye], 0.7 * (down - down.min()) / (0.7 - down.min()))
    return out


def follow(moves, points, columns, shut, R, size, share):
    """moves: (T, N, 3) of every frame; points: (N, 3) at rest; columns: from sides; shut: (2, N, 3) what shuts each eye on the head model, in the frame of
    the character; R, size: from the frame of the head model to that of the character; share: (T, 2) from read
    -> moves, with each eye that far open; eyes that are opened wide stay as they were followed"""
    if not all(columns):
        return moves
    X, D = points @ R / size, moves @ R / size
    ease = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))
    share = np.clip(share, 0, 1)
    share, part = share * ease(share / SHUT - 1), ease((1 - share) / 0.2)
    for eye, columns_ in enumerate(columns):
        close = shut[eye] @ R / size
        rest = opening(X, columns_)
        want = share[:, eye] * (rest + ROUND) - ROUND - (OVER - ROUND) * ease(1 - share[:, eye] / (4 * SHUT))
        low, high = np.full(len(moves), -1.0), np.full(len(moves), 1.5)
        for _ in range(24):  # the opening gets less, the more of the closing is added
            middle = (low + high) / 2
            wide = opening(X + D + middle[:, None, None] * close, columns_) > want
            low, high = np.where(wide, middle, low), np.where(wide, high, middle)
        moves += (middle * part[:, eye])[:, None, None] * shut[eye]
    return moves
