"""The lower jaw is one bone that hangs on its joint before the ears: it turns about the joint, and the joint itself slides a little forward and down.
The head model knows no bones. In a wide open mouth, followed from a front picture that does not show the depth, it pulls the chin off the joint,
and the lower teeth stay behind the skin. Here such a chin comes back to where the bone can bring it. Skin within the reach of the bone stays as it was followed.
The lower teeth and the tongue are on the bone in every frame. The tongue changes its shape as the clip shows it, but it stays inside the mouth: a front picture
does not show how far forward a tongue is, and one that comes through the lower front teeth or lies on the lower lip looks like a jaw that has come loose.
Only a tongue that is clearly put out comes out."""

import numpy as np
from scipy.spatial import cKDTree

SLIDE = 0.015  # m, how far the joint slides at most
SLIDE_TURN = 0.0006  # m per degree: it slides as the mouth opens, a jaw that is hardly open is not pushed forward
TURN = 32.0  # degrees, a mouth open as wide as it goes
WAY = np.array([0.0, -0.5, 0.866])  # the joint slides forward and down
DEPTH = 0.3  # a millimetre in depth, which the clip does not show, counts this much against one in the picture
SLACK, WITH = 0.45, 3.5  # degrees: a smile pulls the skin of the chin a little down over a jaw that stays shut. So much at most the jaw stays behind, from WITH on nothing
EASE = 8.0  # degrees: the skin of a mouth that is hardly open moves by its muscles and is not corrected
THIN = 0.004  # m, so much flatter a stretched lip can lie on the teeth
LIP_FADE = 0.025  # m, within this distance the skin changes from following the lip to following the chin
FRONT = 0.011  # m to each side of the middle: the four lower front teeth, behind which the tongue lies
ROOM = 0.001  # m between the tongue and the back of those teeth
BITE = 0.002  # m that the upper front teeth reach over the lower ones when the teeth are closed
OUT = 0.015, 0.021  # m that a tongue moves forward by itself: up to the first, which no shout passes, it stays in the mouth; from the second on it is put out


def joint(points, ears, size):
    """middle between the two joints of the jaw, in the frame of the head (x to the side, y up, z forward)"""
    e = points[ears]
    return np.array([(e[:, 0].min() + e[:, 0].max()) / 2, np.median(e[:, 1]) + 0.004 * size, np.percentile(e[:, 2], 97) + 0.008 * size])


def carried(move, chin):
    """(N) how much each point goes with the jaw: 0 ... 1. move: (N, 3) of the jaw alone, without brows and lids"""
    way = move[chin].mean(0)
    x = (move @ way) / max(way @ way, 1e-12)
    return np.clip((x - 0.03) / 0.94, 0, 1)


def behind(tongue, crowns, middle):
    """how far (m) a tongue has to go back to lie behind the lower front teeth. tongue: (..., N, 3), crowns: (M, 3) of the lower teeth,
    both where the jaw rests (x to the side, y up, z forward); middle: x of the middle of the jaw"""
    edges = middle + np.linspace(-FRONT, FRONT, 17)
    front = crowns[np.abs(crowns[:, 0] - middle) < FRONT]
    if not len(front):
        return np.zeros(tongue.shape[:-2])
    back = np.full(16, np.inf)
    np.minimum.at(back, np.clip(np.digitize(front[:, 0], edges) - 1, 0, 15), front[:, 2])
    seen = np.isfinite(back)
    back = np.interp(np.arange(16), np.flatnonzero(seen), back[seen])
    column = np.clip(np.digitize(tongue[..., 0], edges) - 1, 0, 15)
    ahead = np.where(np.abs(tongue[..., 0] - middle) < FRONT, tongue[..., 2] - back[column] + ROOM, -np.inf)
    return np.maximum(ahead.max(-1), 0)


def over(tongue, crowns, middle):
    """(..., N, 3) a tongue that is put out, lifted so that it lies on the lower front teeth and these do not come through it. Its root stays. Arguments as in behind"""
    front = crowns[np.abs(crowns[:, 0] - middle) < FRONT + 0.004]
    if not len(front):
        return tongue
    out = tongue.copy()
    back = front[:, 2].min()
    for shape in out.reshape(-1, *tongue.shape[-2:]):
        near, k = cKDTree(shape[:, [0, 2]]).query(front[:, [0, 2]], k=min(12, len(shape)))
        top = np.where(near < 0.004, shape[k, 1], -np.inf).max(1)  # the upper side of the tongue there where a tooth is
        need = np.where(np.isfinite(top), front[:, 1] + ROOM - top, 0).max()
        if need > 0:
            root = shape[:, 2].min()
            x = np.clip((shape[:, 2] - root) / max(back - 0.005 - root, 0.01), 0, 1)
            shape[:, 1] += need * x * x * (3 - 2 * x)
    return out


def seat(points, groups, R, size):
    """how far (m, in the frame of the character) the resting tongue has to go back to lie behind the lower front teeth, and the direction (3)"""
    X = points @ R / size
    middle = X[groups["chin"]].mean(0)[0]
    return float(behind(X[groups["tongue"]], X[groups["crowns"]], middle)) * size, -R[:, 2]


def bite(points, groups, R, size):
    """(N, 3) what closes the resting teeth. The head model rests with its front teeth edge to edge and a little apart, and the jaw does not close further
    than rest: a smile with the teeth together shows both rows whole with a dark gap between them, and the lower teeth stand low behind the lip of an open
    mouth. Closed teeth overlap by BITE: the lower teeth and their gums tilt up at the front about their back teeth, which already meet.
    points: (N, 3) at rest; groups: upper_teeth_and_gums, lower_teeth_and_gums, teeth (N, bool); R, size: from the frame of the head model to that of the character"""
    X = points @ R / size
    low = groups["lower_teeth_and_gums"]
    crowns, above = X[low & groups["teeth"]], X[groups["upper_teeth_and_gums"] & groups["teeth"]]
    middle = crowns[:, 0].mean()
    front, over = crowns[np.abs(crowns[:, 0] - middle) < FRONT / 2], above[np.abs(above[:, 0] - middle) < FRONT / 2]
    out = np.zeros_like(points, dtype=float)
    if not len(front) or not len(over):
        return out
    need = BITE - (front[:, 1].max() - over[:, 1].min())
    back = crowns[crowns[:, 2] < crowns[:, 2].min() + 0.004]
    at = np.array([0, back[:, 1].max(), back[:, 2].mean()])  # where the back teeth meet
    up, ahead = (front - at)[:, 1], (front - at)[:, 2]
    if need <= 0 or ahead.min() <= 0.01:
        return out
    turn, top = 0.0, up.max() + need
    for _ in range(8):  # whichever point of the front teeth is the highest then
        height = up * np.cos(turn) + ahead * np.sin(turn)
        k = height.argmax()
        turn += (top - height[k]) / (ahead[k] * np.cos(turn) - up[k] * np.sin(turn))
    c, s = np.cos(turn), np.sin(turn)
    Q = np.array([[1, 0, 0], [0, c, s], [0, -s, c]])
    out[low] = ((X[low] - at) @ Q.T + at - X[low]) @ R.T * size
    return out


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


def hold(moves, points, groups, share, R, size, tongue=None):
    """moves: (T, N, 3) of every frame; points: (N, 3) at rest; groups: chin, ears, lower_teeth and, where there is one, tongue (N, bool);
    share: from carried; lower_lip and crowns (the lower teeth without their gums) may be missing; R, size: from the frame of the head model to that of the character;
    tongue: (T, n, 3) how the points of the tongue move by themselves, without the jaw; without it the tongue keeps its resting shape
    -> moves, how far each chin was brought back (T, m)"""
    X, D = points @ R / size, moves @ R / size
    at = joint(X, groups["ears"], 1.0)
    chin = X[groups["chin"]].mean(0)
    now = chin + D[:, groups["chin"]].mean(1)
    turn, slide = reach(np.r_[chin[None], now][:, 1:] - at[1:], SLIDE)
    turn, slide = turn[1:], slide[1:]
    x = np.clip(turn / WITH, 0, 1)
    turn = turn - SLACK * 6.75 * x * (1 - x) ** 2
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
    if groups.get("tongue") is not None:  # it lies on the bone, in its own shape, and behind the lower front teeth
        own = np.flatnonzero(groups["tongue"])
        lying = X[own] + (0 if tongue is None else tongue @ R / size)
        if groups.get("crowns") is not None:
            ahead = np.maximum(behind(lying, X[groups["crowns"]], chin[0]) - behind(X[own], X[groups["crowns"]], chin[0]), 0)
            out = np.clip((ahead - OUT[0]) / (OUT[1] - OUT[0]), 0, 1)
            out = out * out * (3 - 2 * out)
            lying = lying - (ahead * (1 - out))[..., None, None] * np.array([0, 0, 1.0])
            for t in np.flatnonzero(out):
                lying[t] += (over(lying[t], X[groups["crowns"]], chin[0]) - lying[t]) * out[t]
        lying = np.broadcast_to(lying, (len(D), len(own), 3))
        on_bone = np.einsum("tab,tnb->tna", Q, lying - at) + at + slide[:, None, None] * WAY - X[own]
        on_bone[:, :, 0] += (now - chin)[:, None, 0]
        change[:, own] = on_bone - D[:, own]
    return moves + (change @ R.T * size).astype(moves.dtype), held * size
