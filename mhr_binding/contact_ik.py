"""Contact-aware two-bone foot IK on a bound MHR animated GLB (CPU, numpy only).

Rewrites only the hip, knee and ankle rotation channels of both legs; mesh, skin, UVs, textures and all other
channels stay byte-identical. Planted feet are locked in xz and lifted out of the floor, flat feet keep the heel
orientation of the stance start, and touch-down/lift-off roll about the toe tip. The knee bends toward a pole
taken from the knee's own frame so nearly straight legs cannot flip into hyperextension.
Ideas follow Kimodo DoContactIK (Apache-2.0) and RGBMoCap contact gating (MIT); no code from either is copied.
"""
import json
import struct

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

# MHR joint indices -> glTF nodes are joint+1 (node 0 is the track root carrying root motion).
LEGS = {"left": dict(hip=2, knee=3, ankle=4, heel=6, ball=7, toe=8, sole=(4, 5, 6, 7, 8)),
        "right": dict(hip=18, knee=19, ankle=20, heel=22, ball=23, toe=24, sole=(20, 21, 22, 23, 24))}
MAX_CORRECTION, HEIGHT_TOL, SPEED_MAX, FADE = .1, .035, .35, 3  # FADE and the other counts are frames of a 24 fps video


def _accessor(raw, gltf, binoff, index):
    a = gltf["accessors"][index]
    bv = gltf["bufferViews"][a["bufferView"]]
    comps = {"SCALAR": 1, "VEC3": 3, "VEC4": 4}[a["type"]]
    if a["componentType"] != 5126 or bv.get("byteStride", comps * 4) != comps * 4:
        raise ValueError("contact IK needs tightly packed float animation accessors")
    return binoff + bv.get("byteOffset", 0) + a.get("byteOffset", 0), a["count"], comps


def _tracks(raw, gltf, binoff):
    nodes, anim = gltf["nodes"], gltf["animations"][0]
    T = np.array([n.get("translation", [0, 0, 0]) for n in nodes], dtype=np.float64)
    R = np.array([n.get("rotation", [0, 0, 0, 1]) for n in nodes], dtype=np.float64)
    channels = {}
    for ch in anim["channels"]:
        s = anim["samplers"][ch["sampler"]]
        if s.get("interpolation", "LINEAR") != "LINEAR":
            raise ValueError("contact IK supports LINEAR animation samplers only")
        channels[(ch["target"]["node"], ch["target"]["path"])] = _accessor(raw, gltf, binoff, s["output"])
    counts = {cnt for _, cnt, _ in channels.values()}
    if len(counts) != 1:
        raise ValueError("contact IK needs one shared keyframe count")
    count = counts.pop()
    t_off, t_cnt, _ = _accessor(raw, gltf, binoff, anim["samplers"][0]["input"])
    times = np.frombuffer(bytes(raw[t_off:t_off + 4 * t_cnt]), np.float32).astype(np.float64)
    local_t, local_r = np.repeat(T[None], count, 0), np.repeat(R[None], count, 0)
    for (node, path), (off, cnt, comps) in channels.items():
        values = np.frombuffer(bytes(raw[off:off + 4 * cnt * comps]), np.float32).reshape(cnt, comps).astype(np.float64)
        if path == "translation":
            local_t[:, node] = values
        elif path == "rotation":
            local_r[:, node] = values
        else:
            raise ValueError("unsupported channel " + path)
    parent = np.full(len(nodes), -1)
    for i, n in enumerate(nodes):
        for c in n.get("children", []):
            parent[c] = i
    return times, local_t, local_r, parent, channels


def _forward(local_t, local_r, parent, upto):
    """World positions and rotations for nodes 0..upto (topologically ordered)."""
    pos = np.zeros((local_t.shape[0], upto + 1, 3))
    rot = [None] * (upto + 1)
    for i in range(upto + 1):
        r_local = Rotation.from_quat(local_r[:, i])
        p = parent[i]
        if p < 0:
            rot[i], pos[:, i] = r_local, local_t[:, i]
        else:
            rot[i] = rot[p] * r_local
            pos[:, i] = pos[:, p] + rot[p].apply(local_t[:, i])
    return pos, rot


def _runs(mask):
    edges = np.flatnonzero(np.diff(np.r_[0, mask.astype(int), 0]))
    return list(zip(edges[::2], edges[1::2]))


def _at(frames, fps):
    return max(1, int(round(frames * fps / 24)))


def _contacts(sole_y, sole_xz, floor, fps):
    speed = np.zeros(len(sole_y))
    speed[1:] = np.linalg.norm(np.diff(sole_xz, axis=0), axis=1) * fps
    mask = (sole_y <= floor + HEIGHT_TOL) & (speed <= SPEED_MAX)
    for a, b in _runs(~mask):
        if a > 0 and b < len(mask) and b - a <= _at(2, fps):
            mask[a:b] = True
    for a, b in _runs(mask):
        if b - a < _at(3, fps):
            mask[a:b] = False
    return mask


def _sole_lift(ankle, sole, turn, flat_heights):
    """How much turning the foot about the ankle raises its lowest sole joint, measured from each joint's height in a flat foot."""
    return (ankle[1] + turn.apply(sole - ankle)[:, 1] - flat_heights).min() - (sole[:, 1] - flat_heights).min()


def _blend_weights(mask, fps=24):
    fade = _at(FADE, fps)
    w = mask.astype(np.float64)
    for a, b in _runs(mask):
        for k in range(1, fade + 1):
            s = 1.0 - k / (fade + 1)
            s = s * s * (3 - 2 * s)
            if a - k >= 0:
                w[a - k] = max(w[a - k], s)
            if b - 1 + k < len(w):
                w[b - 1 + k] = max(w[b - 1 + k], s)
    return w


def _two_bone(h, k, a, target, pole, eps=1e-6):
    """New knee position bending toward `pole`, bone lengths preserved."""
    l1, l2 = np.linalg.norm(k - h), np.linalg.norm(a - k)
    d_vec = target - h
    d = np.clip(np.linalg.norm(d_vec), abs(l1 - l2) + 1e-4, l1 + l2 - 1e-4)
    u = d_vec / max(np.linalg.norm(d_vec), eps)
    bend = pole - np.dot(pole, u) * u
    v = bend / np.linalg.norm(bend)
    x = (l1 * l1 - l2 * l2 + d * d) / (2 * d)
    y = np.sqrt(max(l1 * l1 - x * x, 0.0))
    return h + x * u + y * v, h + d * u


def _knee_pole(pos, rot, leg, min_flex_deg=20.0):
    """Knee-forward direction in the knee's local frame, averaged over clearly bent frames, or the most bent ones."""
    h, k, a = (leg[n] + 1 for n in ("hip", "knee", "ankle"))
    thigh, shin = pos[:, k] - pos[:, h], pos[:, a] - pos[:, k]
    cos = (thigh * shin).sum(1) / np.linalg.norm(thigh, axis=1) / np.linalg.norm(shin, axis=1)
    flex = np.degrees(np.arccos(np.clip(cos, -1, 1)))
    bent = np.flatnonzero(flex > min(min_flex_deg, .9 * flex.max()))
    u = pos[bent, a] - pos[bent, h]
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    off = thigh[bent] - (thigh[bent] * u).sum(1, keepdims=True) * u
    local = rot[k][bent].inv().apply(off / np.linalg.norm(off, axis=1, keepdims=True)).mean(0)
    return local / np.linalg.norm(local)


def _align(v_from, v_to):
    a, b = v_from / np.linalg.norm(v_from), v_to / np.linalg.norm(v_to)
    c = np.cross(a, b)
    s, cosang = np.linalg.norm(c), np.dot(a, b)
    if s < 1e-9:
        return Rotation.identity()
    return Rotation.from_rotvec(c / s * np.arctan2(s, cosang))


def _smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def _metrics(pos, contacts, floor, fps):
    out = {}
    for side, leg in LEGS.items():
        sole = pos[:, [j + 1 for j in leg["sole"]]]
        sole_pt = sole[np.arange(len(sole)), np.argmin(sole[:, :, 1], axis=1)]
        speed = np.zeros(len(sole_pt))
        speed[1:] = np.linalg.norm(np.diff(sole_pt[:, [0, 2]], axis=0), axis=1) * fps
        m = contacts[side]
        out[side] = {"contact_frames": int(m.sum()),
                     "planted_speed_p50_p95_m_s": np.percentile(speed[m], [50, 95]).round(4).tolist() if m.any() else None,
                     "max_penetration_m": float(max(0.0, floor - sole_pt[:, 1].min()))}
    return out


def _leg_targets(pos, rot, leg, mask, sole_track, floor, fps, n):
    fade = _at(FADE, fps)
    ankle = leg["ankle"] + 1
    intervals = _runs(mask)
    weight = _blend_weights(mask, fps)
    lock = np.full((n, 3), np.nan)
    for a, b in intervals:
        anchor = np.median(pos[a:b, ankle], axis=0)
        lock[max(0, a - fade):min(n, b + fade)] = anchor
    targets = {}
    for f in np.flatnonzero(weight > 0):
        A = pos[f, ankle]
        target = A.copy()
        target[[0, 2]] = A[[0, 2]] + weight[f] * (lock[f, [0, 2]] - A[[0, 2]])
        penetration = floor - sole_track[f, 1]
        if penetration > 0:
            target[1] += penetration * weight[f]
        delta = target - A
        if np.linalg.norm(delta) > MAX_CORRECTION:
            target = A + delta * MAX_CORRECTION / np.linalg.norm(delta)
        targets[f] = target
    # Foot flat = heel and ball both down: hold the heel bone's world rotation from the start of that stance.
    down = {}
    for name in ("heel", "ball"):
        p = pos[:, leg[name] + 1]
        down[name] = _contacts(p[:, 1], p[:, [0, 2]], float(np.percentile(p[:, 1], 5)), fps)
    flat = down["heel"] & down["ball"] & mask
    flat_weight, flat_lock = _blend_weights(flat, fps), {}
    for a, b in _runs(flat):
        lock_q = rot[leg["heel"] + 1][a].as_quat()
        for f in range(max(0, a - fade), min(n, b + fade)):
            flat_lock[f] = lock_q
    # Touch-down / lift-off: when the toe tip is the lowest sole point and the foot is not flat-locked,
    # pin the toe tip so the foot rolls about it; the foot keeps its original orientation.
    toe = pos[:, leg["toe"] + 1]
    sole = pos[:, [j + 1 for j in leg["sole"]]]
    pivot = mask & (np.argmin(sole[:, :, 1], axis=1) == leg["sole"].index(leg["toe"])) & (flat_weight < 1.0)
    for a, b in _runs(pivot):
        start = targets.get(a, pos[a, ankle]) - pos[a, ankle]
        anchor, end_offset = toe[a] + start, start
        for f in range(a, b):
            o = anchor - toe[f]
            if np.linalg.norm(o) > MAX_CORRECTION:
                o *= MAX_CORRECTION / np.linalg.norm(o)
            targets[f] = pos[f, ankle] + o
            end_offset = o
        for k in range(1, fade + 1):
            f = b - 1 + k
            if f >= n or pivot[f] or (f in targets and mask[f]):
                break
            targets[f] = pos[f, ankle] + end_offset * (1.0 - _smoothstep(k / (fade + 1)))
    report = {"contact_intervals": [[int(a), int(b)] for a, b in intervals], "flat_frames": int(flat.sum()),
              "toe_pivot_frames": int(pivot.sum())}
    return targets, flat_weight, flat_lock, report


def apply_contact_ik(data):
    """Return (new GLB bytes, report) for an animated MHR GLB given as bytes."""
    raw = bytearray(data)
    n_json = struct.unpack("<I", raw[12:16])[0]
    gltf = json.loads(raw[20:20 + n_json])
    binoff = 20 + n_json + 8
    times, local_t, local_r, parent, channels = _tracks(raw, gltf, binoff)
    n, fps = len(times), 1.0 / float(np.median(np.diff(times)))
    last = max(max(leg["sole"]) for leg in LEGS.values()) + 1
    pos, rot = _forward(local_t, local_r, parent, last)
    sole_tracks = {}
    for side, leg in LEGS.items():
        sole = pos[:, [j + 1 for j in leg["sole"]]]
        sole_tracks[side] = sole[np.arange(len(sole)), np.argmin(sole[:, :, 1], axis=1)]
    floor = float(np.percentile(np.concatenate([s[:, 1] for s in sole_tracks.values()]), 5))
    contacts = {side: _contacts(s[:, 1], s[:, [0, 2]], floor, fps) for side, s in sole_tracks.items()}

    new_r = local_r.copy()
    report = {"fps": fps, "frames": n, "floor_y": floor, "legs": {}}
    residuals = []
    for side, leg in LEGS.items():
        hip, knee, ankle = leg["hip"] + 1, leg["knee"] + 1, leg["ankle"] + 1
        targets, flat_weight, flat_lock, leg_report = _leg_targets(pos, rot, leg, contacts[side], sole_tracks[side], floor, fps, n)
        pole_local = _knee_pole(pos, rot, leg)
        sole_joints = [j + 1 for j in leg["sole"]]
        flat_heights = np.percentile(pos[:, sole_joints, 1], 5, axis=0)
        corrections = []
        for f, target in sorted(targets.items()):
            H, K, A = pos[f, hip], pos[f, knee], pos[f, ankle]
            r_ankle_world = rot[ankle][f]
            if flat_weight[f] > 0 and f in flat_lock:
                heel_now = rot[leg["heel"] + 1][f]
                pair = Rotation.from_quat(np.stack([heel_now.as_quat(), flat_lock[f]]))
                heel_target = Slerp([0.0, 1.0], pair)([flat_weight[f]])[0]
                r_ankle_world = heel_target * (r_ankle_world.inv() * heel_now).inv()
                target = target - (0.0, _sole_lift(A, pos[f, sole_joints], r_ankle_world * rot[ankle][f].inv(), flat_heights), 0.0)
            K2, A2 = _two_bone(H, K, A, target, rot[knee][f].apply(pole_local))
            corrections.append(float(np.linalg.norm(A2 - A)))
            residuals.append(float(np.linalg.norm(A2 - target)))
            d_hip = _align(K - H, K2 - H)
            r_hip_new = d_hip * rot[hip][f]
            d_knee = _align(d_hip.apply(A - K), A2 - K2)
            r_knee_new = d_knee * d_hip * rot[knee][f]
            new_r[f, hip] = (rot[parent[hip]][f].inv() * r_hip_new).as_quat()
            new_r[f, knee] = (r_hip_new.inv() * r_knee_new).as_quat()
            new_r[f, ankle] = (r_knee_new.inv() * r_ankle_world).as_quat()  # keep the foot's world orientation
        report["legs"][side] = {**leg_report, "corrected_frames": len(targets),
                                "max_applied_correction_m": max(corrections) if corrections else 0.0}
    report["ik_target_residual_m"] = {"p95": float(np.percentile(residuals, 95)) if residuals else 0.0,
                                      "max": max(residuals) if residuals else 0.0}
    leg_nodes = sorted({leg[k] + 1 for leg in LEGS.values() for k in ("hip", "knee", "ankle")})
    for node in leg_nodes:
        q = new_r[:, node]
        for f in range(1, len(q)):
            if np.dot(q[f], q[f - 1]) < 0:
                q[f] = -q[f]
    pos2, _ = _forward(local_t, new_r, parent, last)
    report["before"] = _metrics(pos, contacts, floor, fps)
    report["after"] = _metrics(pos2, contacts, floor, fps)
    for node in leg_nodes:
        if (node, "rotation") not in channels:
            raise ValueError(f"node {node} has no rotation channel")
        off, cnt, comps = channels[(node, "rotation")]
        raw[off:off + 4 * cnt * comps] = new_r[:, node].astype(np.float32).tobytes()
    return bytes(raw), report
