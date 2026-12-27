"""Hold the head of the character as the actor holds theirs.

The body estimator guesses from one picture of a whole person how far the head is bowed: for the actor in every frame, and once for the
character on its sheet. Each guess can be wrong by several degrees and stays so, and the character then looks up or down through the whole clip
(from 8 degrees too high to 14 too low on the characters so far). A raised chin also makes the jaw look wide and the ears low.
The landmarks of the face show both heads as they are. Their difference is one turn for the whole animation, so the motion keeps its timing.
"""

import logging
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rn

from .clip_fit import threadpool_limits
from .glb_edit import Writer, accessor, load
from .head_mesh import head_joint

LEVEL_KEY = "merita_level"  # as in mhr_binding.level_pose, in the extras of the animation
CAMERA = 3.5  # m from the face, as in the fit of the portraits
FRONT = 60  # degrees; a head that is turned further shows too little of the face
MOST = 20  # degrees; a larger difference has another cause, such as a close-up from another height
LEAN = 7  # degrees; so far the estimator lets a body lean that was filmed from a level camera (3 to 6 were measured)
STEADY = 6  # degrees; how much the difference may vary over the clip
LIVELY = ("lower_lip_region", "upper_lip_region", "lower_lip", "upper_lip", "chin_region", "left_cheek_region", "right_cheek_region")


def rigid_marks(groups, marks):
    """which landmarks lie on skin that hardly moves when a face speaks and laughs"""
    moving = np.any([groups[k] for k in LIVELY], axis=0)
    return (groups["skin_exterior"] & groups["hockey_mask"] & ~groups["mouth_sock"] & ~groups["eye_sockets"] & ~moving)[marks]


def head_turns(xy, sigma, points, normals):
    """(T, 3) rotation vector of the head in every frame, x right, y up, z to the camera. xy, sigma: landmarks in pixels, points: the same on the head of this person"""
    centre = points.mean(0)
    size = np.ptp(points[:, 1])

    def one(t):
        height = max(float(np.ptp(xy[t], axis=0)[1]), 1.0)
        seen, trust = xy[t] / height * 300.0, 1 / np.clip(sigma[t] / height * 300.0, 1.5, 30)

        def miss(p, w):
            y = (points - centre) @ Rn.from_rotvec(p[:3]).as_matrix().T
            k = np.exp(p[3]) / (1 - y[:, 2] / CAMERA)
            return ((np.stack((y[:, 0] * k + p[4], -y[:, 1] * k + p[5]), 1) - seen) * w[:, None]).ravel()

        first = [least_squares(miss, [0, yaw, 0, np.log(300 / size), *seen.mean(0)], args=(trust,), loss="soft_l1") for yaw in (0, 0.8, -0.8)]
        p = min(first, key=lambda r: r.cost).x
        for _ in range(2):
            p = least_squares(miss, p, args=(trust * ((normals @ Rn.from_rotvec(p[:3]).as_matrix().T)[:, 2] > 0.05),), loss="soft_l1").x
        return p[:3]

    with threadpool_limits(limits=1), ThreadPoolExecutor(8) as pool:
        return np.array(list(pool.map(one, range(len(xy)))))


def camera_tilt(level):
    """How the camera was tilted, from the turn that levelled the body. What is no more than the usual error of the estimator does not count, or it would be passed on to the head"""
    turn = Rn.from_matrix(np.asarray(level, "f8")).as_rotvec()
    angle = np.linalg.norm(turn)
    return Rn.from_rotvec(turn * max(0.0, angle - np.radians(LEAN)) / max(angle, 1e-9))


def tilt_error(head, actor):
    """(forward, sideways, spread) in degrees: what turns the heads of the character (T, 3, 3) into those of the actor (T, 3), seen from the head"""
    known = np.isfinite(actor).all(1)
    known[known] = np.abs(Rn.from_rotvec(actor[known]).as_euler("YXZ", degrees=True)[:, 0]) < FRONT
    if known.sum() < 5:
        return None
    _, forward, sideways = (Rn.from_matrix(head[known]).inv() * Rn.from_rotvec(actor[known])).as_euler("YXZ", degrees=True).T
    spread = lambda x: np.subtract(*np.percentile(x, (84, 16))) / 2
    return float(np.median(forward)), float(np.median(sideways)), float(max(spread(forward), spread(sideways)))


def hold_head(src, out, face, actor, start, level=None):
    """Turn neck and head of the animated character and save it to `out`.
    face: 3x3, how the fitted face lies in the bind pose; actor: from head_turns, from animation frame `start` on; level: 3x3, what the motion was levelled with"""
    d, b = load(src)
    skin, animation = d["skins"][0], d["animations"][0]
    a = d["meshes"][0]["primitives"][0]["attributes"]
    sets = [k for k in (0, 1) if f"JOINTS_{k}" in a]
    joints, weights = (np.concatenate([accessor(d, b, a[f"{name}_{k}"]) for k in sets], 1) for name in ("JOINTS", "WEIGHTS"))
    top = skin["joints"][head_joint(accessor(d, b, a["POSITION"]), joints, weights)]
    parent = {c: i for i, n in enumerate(d["nodes"]) for c in n.get("children", [])}
    path = [top]
    while path[-1] in parent:
        path.append(parent[path[-1]])
    inverse = accessor(d, b, skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)[:, :3, :3].astype("f8")
    channels = {c["target"]["node"]: c for c in animation["channels"] if c["target"].get("path") == "rotation" and "node" in c["target"]}
    outputs = {node: animation["samplers"][c["sampler"]]["output"] for node, c in channels.items()}
    count = max(d["accessors"][outputs[n]]["count"] for n in path if n in outputs)

    def local(node):
        q = accessor(d, b, outputs[node]) if node in outputs else np.array([d["nodes"][node].get("rotation", [0, 0, 0, 1])])
        return Rn.from_quat(np.repeat(q, count // len(q), 0)).as_matrix()

    turned = {None: np.repeat(np.eye(3)[None], count, 0)}  # of every joint from the root to the head, in the world
    for node in path[::-1]:
        turned[node] = turned[parent.get(node)] @ local(node)
    against_bind = lambda node: turned[node] @ inverse[skin["joints"].index(node)]
    n = min(len(actor), count - start)
    wanted = np.array(actor[:n], "f8")
    known = np.isfinite(wanted).all(1)
    if level is not None and known.any():
        wanted[known] = (camera_tilt(level) * Rn.from_rotvec(wanted[known])).as_rotvec()
    found = tilt_error(against_bind(top)[start : start + n] @ face, wanted)
    why = None
    if found is None:
        why = "the face is seen in too few frames"
    elif max(abs(found[0]), abs(found[1])) > MOST:
        why = f"it differs by {max(abs(found[0]), abs(found[1])):.0f} degrees from the face in the video, more than a wrong guess explains"
    elif found[2] > STEADY:
        why = f"its difference to the face in the video is not steady ({found[2]:.0f} degrees)"
    if why:
        logging.getLogger("MeRiTA").warning("The tilt of the head is left as it is: %s.", why)
        Writer(d, b).save(out)
        return {"head_tilt_corrected_deg": None, "head_tilt_left": why}
    whole = Rn.from_euler("YXZ", [0, *found[:2]], degrees=True).as_rotvec() @ face.T  # about axes of the bind pose
    w, new = Writer(d, b), {}
    for node, share in ((path[1], 0.5), (top, 1.0)):
        joint = skin["joints"].index(node)
        new[node] = against_bind(node) @ Rn.from_rotvec(whole * share).as_matrix() @ inverse[joint].T
        above = new.get(parent[node], turned[parent.get(node)])
        q = Rn.from_matrix(above.transpose(0, 2, 1) @ new[node]).as_quat()
        q[1:] *= np.cumprod(np.where((q[1:] * q[:-1]).sum(1) < 0, -1, 1))[:, None]  # the short way between two frames
        put = w.accessor(q.astype("<f4"), "VEC4")
        animation["samplers"].append({**animation["samplers"][channels[top]["sampler"]], "output": put})
        if node not in channels:
            animation["channels"].append(channels.setdefault(node, {"target": {"node": node, "path": "rotation"}}))
        channels[node]["sampler"] = len(animation["samplers"]) - 1
    w.save(out)
    return {"head_tilt_corrected_deg": {"forward": round(found[0], 1), "sideways": round(found[1], 1)}, "head_tilt_spread_deg": round(found[2], 1)}
