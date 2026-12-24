"""Keep an untucked shirt hem on the pelvis instead of letting it follow the thighs.

MHR leg weights reach a few centimetres above the hip joint, so a hem that overhangs the trousers is dragged down
over a raised thigh as a flap. The hem is found at the hold pose (animation 0, t=0) as the shirt/trouser colour
boundary per azimuth around the pelvis (the geometric overhang step is too faint at the hips and buttocks to detect).
Not in the bind pose: the old leg weights stretch the hem down the thighs there, which gave 4-5 cm steps between
neighbouring bins and shirt barbs over the trousers. Leg-chain weight on the rows above the hem moves to the pelvis
and ramps back in over RAMP below it, so the trousers take the transition. Rebinding at the same pose keeps the hold
pose, as in neck_weight_blend.
"""
from pathlib import Path

import numpy as np

from .arm_weight_blend import _CLAVICLES, _overwrite, _subtree
from .export import _write_glb
from .glb import read_accessor, read_glb
from .glb_scene import evaluate_glb_scene, load_glb_scene
from .neck_weight_blend import _rows
from .skinning import blend_skin_matrices, evaluate_nodes, rebind_for_weights

PELVIS, HIPS = 1, (2, 18)
RAMP = .05
BAND, BIN, AZ_BINS = (-.15, .12), .005, 36
SHIRT_Y, TROUSER_Y, MIN_CONTRAST, COVERAGE = (.06, .12), (-.15, -.10), .12, .6


def _hem_height(rel, rgb):
    """Per azimuth bin, the bind height (relative to the hips) where shirt colour gives way to trouser colour.

    Shirt and trouser reference colours are the medians of fixed bands well above and below the hips; each vertex
    takes the nearer one. Scanning down, the hem is the first height row where trouser colour is the majority.
    Returns nan where no such row exists, or everywhere when the two garments are not distinguishable.
    """
    shirt = np.median(rgb[(rel[:, 1] > SHIRT_Y[0]) & (rel[:, 1] < SHIRT_Y[1])], 0)
    trousers = np.median(rgb[(rel[:, 1] > TROUSER_Y[0]) & (rel[:, 1] < TROUSER_Y[1])], 0)
    hem = np.full(AZ_BINS, np.nan)
    if np.linalg.norm(shirt - trousers) < MIN_CONTRAST:
        return hem
    is_trouser = np.linalg.norm(rgb - trousers, axis=1) < np.linalg.norm(rgb - shirt, axis=1)
    az = ((np.degrees(np.arctan2(rel[:, 0], rel[:, 2])) + 180) // (360 / AZ_BINS)).astype(int) % AZ_BINS
    yb = ((rel[:, 1] - BAND[0]) // BIN).astype(int)
    rows = int(round((BAND[1] - BAND[0]) / BIN))
    count = np.zeros((AZ_BINS, rows)); trouser = np.zeros((AZ_BINS, rows))
    np.add.at(count, (az, yb), 1); np.add.at(trouser, (az, yb), is_trouser)
    for a in range(AZ_BINS):
        for y in range(rows - 1, -1, -1):
            if count[a, y] and trouser[a, y] > count[a, y] / 2:
                hem[a] = BAND[0] + (y + 1) * BIN
                break
    return hem


def around(hem):
    """The hem height all around: gaps bridged from both sides, then the median of 5 neighbours. hem: per azimuth bin, some nan"""
    known = np.flatnonzero(np.isfinite(hem))
    hem = np.interp(np.arange(len(hem)), known, hem[known], period=len(hem))
    ring = np.r_[hem[-2:], hem, hem[:2]]
    return np.array([np.median(ring[i:i + 5]) for i in range(len(hem))])


def fix_hem_weights(src, dst):
    """Write `dst` with the shirt hem moved off the leg chains; return a small report."""
    document, original = read_glb(src)
    binary = bytearray(original)
    prim = document["meshes"][0]["primitives"][0]
    a = prim["attributes"]
    V = read_accessor(document, original, a["POSITION"]).astype(np.float64)
    N = read_accessor(document, original, a["NORMAL"]).astype(np.float64)
    J, stored = _rows(document, original, a)
    W = stored.astype(np.float64)
    W /= W.sum(1, keepdims=True)
    skin = document["skins"][0]
    slot = {n: j for j, n in enumerate(skin["joints"])}
    parent = {c: i for i, n in enumerate(document["nodes"]) for c in n.get("children", [])}
    parents = [slot.get(parent.get(n), -1) for n in skin["joints"]]
    legs = sorted(set().union(*(_subtree(parents, h) for h in HIPS)))
    arms = sorted(set().union(*(_subtree(parents, c) for c in _CLAVICLES)))
    world, _ = evaluate_nodes(document, original, 0, 0.)
    ibm = read_accessor(document, original, skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)
    M = np.stack([world[nd] @ ibm[j] for j, nd in enumerate(skin["joints"])])
    old = blend_skin_matrices(J, W, M)
    hold = np.einsum("vij,vj->vi", old, np.c_[V, np.ones(len(V))])[:, :3]
    hip = np.mean([world[skin["joints"][h]][:3, 3] for h in HIPS], 0)
    leg_w = (W * np.isin(J, legs)).sum(1)
    rel_y = hold[:, 1] - hip[1]
    body = ((W * np.isin(J, arms)).sum(1) < .05) & (rel_y > BAND[0])
    torso = body & (rel_y < BAND[1])
    centre = np.r_[np.median(hold[torso, 0]), hip[1], np.median(hold[torso, 2])]
    rel = hold - centre
    base = evaluate_glb_scene(load_glb_scene(src))[0]
    texture = base.material.texture
    th, tw = texture.shape[:2]
    texel = np.clip((base.uv * [tw, th]).astype(int), 0, [tw - 1, th - 1])
    rgb = texture[texel[:, 1], texel[:, 0], :3] / 255.0
    hem = _hem_height(rel[torso], rgb[torso])
    report = {"hem_bins": int(np.isfinite(hem).sum())}
    if report["hem_bins"] < COVERAGE * AZ_BINS:
        _write_glb(Path(dst), document, original)
        return {**report, "changed_rows": 0, "reason": "no shirt/trouser colour boundary"}
    hem = around(hem)
    az = ((np.degrees(np.arctan2(rel[:, 0], rel[:, 2])) + 180) // (360 / AZ_BINS)).astype(int) % AZ_BINS
    # Leg weight is removed above the hem and ramps back to its original value RAMP below it. It reaches above BAND,
    # so the whole shirt is included: stopping at BAND leaves a weight step that tears the waist in a squat.
    keep = np.clip((hem[az] - rel_y) / RAMP, 0, 1)
    rows = np.flatnonzero(body & (leg_w > 0) & (keep < 1))
    NJ, NW = J.copy(), W.copy()
    on_leg = np.isin(J[rows], legs)
    moved = (NW[rows] * on_leg).sum(1) * (1 - keep[rows])
    NW[rows] = np.where(on_leg, NW[rows] * keep[rows, None], NW[rows])
    # Put the moved weight on the pelvis: its existing slot, else the lightest slot (renormalised after).
    has = J[rows] == PELVIS
    target = np.where(has.any(1), has.argmax(1), NW[rows].argmin(1))
    NW[rows, target] = np.where(has.any(1), NW[rows, target], 0.) + moved
    NJ[rows, target] = PELVIS
    NW[rows] /= NW[rows].sum(1, keepdims=True)
    NV, NN = V.copy(), N.copy()
    NV[rows], NN[rows] = rebind_for_weights(V[rows], N[rows], old[rows], blend_skin_matrices(NJ[rows], NW[rows], M))
    k = J.shape[1]
    dt = read_accessor(document, original, a["JOINTS_0"]).dtype
    for i, key in enumerate(("JOINTS_0", "JOINTS_1")[:k // 4]):
        _overwrite(document, binary, a[key], NJ[:, 4 * i:4 * i + 4].astype(dt))
        _overwrite(document, binary, a[key.replace("JOINTS", "WEIGHTS")], NW[:, 4 * i:4 * i + 4].astype("<f4"))
    st = NV.astype("<f4")
    _overwrite(document, binary, a["POSITION"], st)
    _overwrite(document, binary, a["NORMAL"], NN.astype("<f4"))
    document["accessors"][a["POSITION"]].update(min=st.min(0).tolist(), max=st.max(0).tolist())
    _write_glb(Path(dst), document, bytes(binary))
    return {**report, "hem_height_below_hip_mm": [round(-1000 * float(h)) for h in hem], "changed_rows": int(len(rows)),
            "moved_weight_mean": round(float(moved.mean()), 3), "bind_shift_m_max": float(np.linalg.norm(NV[rows] - V[rows], axis=1).max(initial=0))}
