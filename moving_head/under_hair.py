"""Keeps a lively face from coming through the hair that lies on it.

Hair rests about a millimetre above the forehead and the temples, but a laugh or a squint moves the skin there by several millimetres.
Skin that hair covers cannot be seen, so there the expressions fade out, and on the forehead they do so towards the hairline, where hair and skin hold each other.
At the rest of the rim the hair is lifted by what is left."""

import numpy as np
from scipy.spatial import cKDTree

from .glb_edit import accessor

SHOULDERS = slice(38, 110)  # joints of the skeleton: both collar bones, arms and hands
UPPER_ARMS = [39, 75]
CHEST = 0.1  # m below the shoulder joints

FADE = 6.0e-3  # m, the expressions fade out over this distance under the hair
HOLDS = 18e-3  # m, on the forehead the expressions fade out over this distance towards the hairline
GAP = 0.6e-3  # m, between the hair and the furthest position of the skin below it
INSIDE = ("teeth_gums", "tongue")
sm = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))


def moving_skin(d, b):
    """(primitives of the face that show skin, weights of the expressions per frame), or None without a moving face"""
    i = next((i for i, m in enumerate(d["meshes"]) if m.get("name") == "gnm_face"), None)
    if i is None:
        return None
    nodes = {k for k, n in enumerate(d["nodes"]) if n.get("mesh") == i}
    weights = [
        accessor(d, b, a["samplers"][c["sampler"]]["output"]).astype("f4")
        for a in d.get("animations", [])
        for c in a["channels"]
        if c["target"].get("path") == "weights" and c["target"].get("node") in nodes
    ]
    names = [m.get("name") for m in d["materials"]]
    skin = [q for q in d["meshes"][i]["primitives"] if q.get("targets") and names[q["material"]] not in INSIDE]
    if not weights or not skin:
        return None
    return skin, weights[0].reshape(-1, len(skin[0]["targets"]))


def reach(weights, targets, normals):
    """How far (m) the skin gets outwards at most. weights: frames x targets, targets: targets x points x 3"""
    used = np.abs(weights).max(0) > 1e-6
    out = np.zeros(len(normals), "f4")
    along = np.einsum("kic,ic->ki", targets[used], normals.astype("f4"))
    for w in np.array_split(weights[:, used], len(weights) // 64 + 1):
        out = np.maximum(out, (w @ along).max(0))
    return out


def cover(points, hair, near=2.5e-3):
    """0 where the skin shows ... 1 well under the hair. hair: points of the hair body, not of its rim that goes under the skin"""
    open_ = cKDTree(hair).query(points, workers=8)[0] > near
    if open_.all() or not open_.any():
        return np.full(len(points), 0.0 if open_.all() else 1.0)
    return sm(cKDTree(points[open_]).query(points, workers=8)[0] / FADE)


def hairline_holds(points, hair, eyes):
    """0 to 1: how much the hair that grows there keeps the skin beside it still. eyes: their height. The brows move freely, and so does the skin beside hair that only hangs before it"""
    return sm((HOLDS - cKDTree(hair).query(points, workers=8)[0]) / HOLDS) * sm((points[:, 1] - eyes - 0.022) / 0.018)


def raise_hair(points, share, spread, skin, normals, out, reach_of=4e-3):
    """How far each point of the hair body goes outwards, and in which direction.
    share: 1 for real hair, 0 for the rim under the skin; spread: mean over the neighbours on the hair body; out: reach of the skin that is left"""
    tree = cKDTree(skin)
    d, j = tree.query(points, k=12, workers=8)
    height = ((points - skin[j[:, 0]]) * normals[j[:, 0]]).sum(1)
    top = np.where(d < np.maximum(reach_of, d[:, :1] + 1e-3), out[j], 0).max(1)
    need = np.maximum(top + GAP - height, 0) * (d[:, 0] < 0.012) * (top > 1e-4) * sm((share - 0.35) / 0.3)
    up = need
    for _ in range(8):  # a gentle slope around every raised spot instead of a step
        up = np.maximum(need, spread(up))
    return np.minimum(up, 0.008) * sm(share / 0.3), normals[j[:, 0]]


def calm(d, b, writer, skin, shares):
    """The expressions of the covered skin, scaled by 1 - share."""
    n = 0
    done = {}
    for q, share in zip(skin, shares):
        if share.max() < 1e-3:
            continue
        keep = (1 - share).astype("f4")[:, None]
        for t in q["targets"]:
            for key, i in t.items():
                if (i, id(share)) not in done:
                    x = accessor(d, b, i)
                    done[i, id(share)] = writer.accessor(x * keep, "VEC3", 34962, key == "POSITION") if np.abs(x).max() > 0 else i
                t[key] = done[i, id(share)]
        n += int((share > 0.5).sum())
    return n


def lies_on_the_shoulders(low, joints):
    """Long hair does, down to the chest and the back. Shorter hair only touched them in the pose of the character sheet. low: the height at which the hair
    ends; joints: places in the rest pose"""
    return low < joints[UPPER_ARMS, 1].mean() - CHEST


def hang_from(weights, head):
    """What the shoulders and the arms would carry goes to the head. weights: (N, joints)"""
    free = weights.copy()
    free[:, SHOULDERS] = 0
    free[:, head] += weights[:, SHOULDERS].sum(1)
    return free


def four_bones(weights):
    """The four strongest bones of every point (N, 4) and their shares. The fifth is taken off them all: where two bones change places the share is zero,
    so that neighbours that chose differently still move together"""
    order = np.argsort(-weights, 1)[:, :5]
    share = np.take_along_axis(weights, order, 1)
    if share.shape[1] == 5:
        share = share[:, :4] - share[:, 4:]
        order = order[:, :4]
    elif lacking := max(4 - share.shape[1], 0):  # short hair may follow fewer bones than that
        share, order = (np.pad(x, ((0, 0), (0, lacking))) for x in (share, order))
    return order, share / np.maximum(share.sum(1, keepdims=True), 1e-12)


def border(quads, count):
    """Which of the `count` points lie at the edge of a surface of four-cornered faces"""
    e = np.sort(np.concatenate([quads[:, [k, (k + 1) % 4]] for k in range(4)]), 1)
    e, used = np.unique(e, axis=0, return_counts=True)
    out = np.zeros(count, bool)
    out[e[used == 1]] = True
    return out


def buried(points, hair, share, edge=0.015, near=0.012):
    """Which points lie close to the hair body and further than `edge` from where it ends (share: 1 = hair, 0 = its rim under the skin)"""
    out = np.zeros(len(points), bool)
    whole = share > 0.7
    if not whole.any():
        return out
    inside = np.ones(len(hair), bool) if whole.all() else cKDTree(hair[~whole]).query(hair, distance_upper_bound=edge, workers=8)[0] > edge
    distance, j = cKDTree(hair).query(points, distance_upper_bound=near, workers=8)
    found = np.isfinite(distance)
    out[found] = inside[j[found]] & whole[j[found]]
    return out
