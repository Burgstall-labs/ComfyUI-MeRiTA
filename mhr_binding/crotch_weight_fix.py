"""Keep the crotch of the trousers on the pelvis instead of letting the thighs drag it down.

The leg weights of the body model meet between the thighs along a line: a few millimetres to one side the cloth follows the
left leg, to the other side the right leg. Trousers part a little below the crotch of the body, where the weights are
almost only leg. In a kick or a split the crotch then leaves the pelvis and the narrow strip between the thighs stretches
into a web that hangs down to the middle of the thigh. Here the crotch line follows the pelvis and hands over to the
thighs within RADIUS. Rebinding at the hold pose keeps that pose, as in hem_weight_fix.
"""
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .arm_weight_blend import _overwrite, _subtree
from .export import _write_glb
from .glb import read_accessor, read_glb
from .neck_weight_blend import _rows
from .skinning import blend_skin_matrices, evaluate_nodes, rebind_for_weights

PELVIS, HIPS, KNEES = 1, (2, 18), (3, 19)
# All lengths are shares of the distance between hip and knee. The crotch of the body model itself is .26 below the hip joints.
LOWEST_CROTCH = .55  # legs that are still in one piece here are a skirt or a robe
RADIUS, SMOOTH = .16, .06  # reach of the pelvis around the crotch line; half width of the change from one leg to the other
KEEP = .7  # share of the pelvis on the crotch line itself


def _parting(points, faces, thigh):
    """How far below the hips (points are relative to them) the surface falls into a left and a right leg; None for a skirt."""
    _, weld = np.unique(np.round(points, 5), axis=0, return_inverse=True)
    weld = weld.ravel()
    T, n = weld[faces], weld.max() + 1
    y, x = np.zeros(n), np.zeros(n)
    y[weld], x[weld] = points[:, 1], points[:, 0]
    T = T[(y[T] > -1.2 * thigh).all(1) & (y[T] < 0).all(1)]
    knee = (y < -.85 * thigh) & (y > -1.1 * thigh)
    if not (knee & (x > 0)).any() or not (knee & (x < 0)).any():
        return None

    def joined(depth):
        k = T[(y[T] < -depth).all(1)]
        label = connected_components(coo_matrix((np.ones(2 * len(k)), (np.r_[k[:, 0], k[:, 1]], np.r_[k[:, 1], k[:, 2]])), (n, n)), directed=False)[1]
        return np.bincount(label[knee & (x > 0)]).argmax() == np.bincount(label[knee & (x < 0)]).argmax()

    low, high = 0., LOWEST_CROTCH * thigh
    if joined(high):
        return None
    for _ in range(9):
        middle = (low + high) / 2
        low, high = (middle, high) if joined(middle) else (low, middle)
    return high


def fix_crotch_weights(src, dst):
    """Write `dst` with the crotch on the pelvis; return a small report."""
    document, original = read_glb(src)
    binary = bytearray(original)
    prim = document["meshes"][0]["primitives"][0]
    a = prim["attributes"]
    V = read_accessor(document, original, a["POSITION"]).astype(np.float64)
    N = read_accessor(document, original, a["NORMAL"]).astype(np.float64)
    F = read_accessor(document, original, prim["indices"]).reshape(-1, 3).astype(np.int64)
    J, stored = _rows(document, original, a)
    W = stored.astype(np.float64)
    W /= W.sum(1, keepdims=True)
    skin = document["skins"][0]
    slot = {n: j for j, n in enumerate(skin["joints"])}
    parent = {c: i for i, n in enumerate(document["nodes"]) for c in n.get("children", [])}
    parents = [slot.get(parent.get(n), -1) for n in skin["joints"]]
    legs = [sorted(_subtree(parents, h)) for h in HIPS]
    world, _ = evaluate_nodes(document, original, 0, 0.)
    ibm = read_accessor(document, original, skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)
    M = np.stack([world[nd] @ ibm[j] for j, nd in enumerate(skin["joints"])])
    old = blend_skin_matrices(J, W, M)
    hold = np.einsum("vij,vj->vi", old, np.c_[V, np.ones(len(V))])[:, :3]
    joint = lambda k: world[skin["joints"][k]][:3, 3]
    hip = (joint(HIPS[0]) + joint(HIPS[1])) / 2
    thigh = float(np.linalg.norm(hip - (joint(KNEES[0]) + joint(KNEES[1])) / 2))
    side = joint(HIPS[0]) - joint(HIPS[1])
    side = np.array([side[0], 0., side[2]]) / np.hypot(side[0], side[2])
    front = np.cross(side, (0., 1., 0.))
    rel = (hold - hip) @ np.stack([side, (0., 1., 0.), front], 1)  # x to the left leg, y up
    leg_w = np.stack([(W * np.isin(J, group)).sum(1) for group in legs])
    lower = np.flatnonzero((rel[F, 1] < 0).all(1) & (leg_w.sum(0)[F] > .05).all(1))  # not the hands beside the thighs
    parting = _parting(rel, F[lower], thigh)
    if parting is None:
        _write_glb(Path(dst), document, original)
        return {"changed_rows": 0, "reason": "the legs do not part below the hips: a skirt, a robe or no legs"}
    up, across = rel[:, 1] + parting, rel[:, 0] / (SMOOTH * thigh)
    distance = np.hypot(rel[:, 0], up) / (RADIUS * thigh)
    # Above the crotch line both halves are one piece of cloth, so the change is smoothed all the way up the middle seam.
    near = np.clip(2 - np.abs(across), 0, 1) * np.clip(2 + 2 * up / (RADIUS * thigh), 0, 1)
    rows = np.flatnonzero(((distance < 1) | (near > 0)) & (leg_w.sum(0) > .001))
    u = np.clip(1 - distance[rows], 0, 1)
    share = KEEP * u * u * u * (u * (6 * u - 15) + 10)
    # Dense weights of the rows, so that the pelvis and both thighs always have room.
    count = len(skin["joints"])
    D = np.zeros((len(rows), count))
    np.add.at(D, (np.arange(len(rows))[:, None], J[rows]), W[rows])
    before = D.copy()
    # Across the middle the leg share changes over from one leg to the other within SMOOTH instead of on a line.
    left, right = D[:, legs[0]].sum(1), D[:, legs[1]].sum(1)
    both = left + right
    ramp = np.clip(.5 + across[rows] / 2, 0, 1)
    ramp = ramp * ramp * (3 - 2 * ramp)
    wanted = near[rows] * ramp * both + (1 - near[rows]) * left
    for group, now, new in ((legs[0], left, wanted), (legs[1], right, both - wanted)):
        D[:, group] *= (new / np.maximum(now, 1e-9))[:, None] * (now > 1e-6)[:, None]
        D[now <= 1e-6, group[0]] += new[now <= 1e-6]
    D *= (1 - share)[:, None]
    D[:, PELVIS] += share
    k = J.shape[1]
    top = np.argsort(-D, 1)[:, :k]
    NW = W.copy()
    NJ = J.copy()
    NJ[rows], NW[rows] = top, np.take_along_axis(D, top, 1)
    NW[rows] /= NW[rows].sum(1, keepdims=True)
    NV, NN = V.copy(), N.copy()
    NV[rows], NN[rows] = rebind_for_weights(V[rows], N[rows], old[rows], blend_skin_matrices(NJ[rows], NW[rows], M))
    dt = read_accessor(document, original, a["JOINTS_0"]).dtype
    for i, key in enumerate(("JOINTS_0", "JOINTS_1")[:k // 4]):
        _overwrite(document, binary, a[key], NJ[:, 4 * i:4 * i + 4].astype(dt))
        _overwrite(document, binary, a[key.replace("JOINTS", "WEIGHTS")], NW[:, 4 * i:4 * i + 4].astype("<f4"))
    st = NV.astype("<f4")
    _overwrite(document, binary, a["POSITION"], st)
    _overwrite(document, binary, a["NORMAL"], NN.astype("<f4"))
    document["accessors"][a["POSITION"]].update(min=st.min(0).tolist(), max=st.max(0).tolist())
    _write_glb(Path(dst), document, bytes(binary))
    return {"legs_part_below_hips_mm": round(1000 * parting), "changed_rows": int(len(rows)),
            "pelvis_share_added_mean": round(float((D[:, PELVIS] - before[:, PELVIS]).mean()), 3),
            "bind_shift_m_max": float(np.linalg.norm(NV[rows] - V[rows], axis=1).max(initial=0))}
