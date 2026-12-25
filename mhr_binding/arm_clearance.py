"""Keep the arms out of the character's own body in a bound, animated MHR GLB (CPU, numpy and scipy).

The motion copies the joint angles of the person in the video. On a wider body the same angles push the elbows into
the flanks, and only the bound GLB holds the character's real surface. Per arm and frame this solves a small
correction, a turn of the shoulder joint (3 angles in the clavicle's frame) and a change of the elbow bend (1 angle),
over all frames together:

    mean over arm points of (depth inside the body + margin)^2     keep the arm out
    + LAMBDA |x|^2 + KAPPA |wrist moved|^2                         change little, leave the hand where it was
    + TOUCH and PIN terms                                          a hand that touched the body still touches it there
    + MU |x' |^2 + NU |x''|^2                                      no jitter, soft start and end

Only the rotation channels of the two shoulders and elbows are rewritten, and only where an arm needs it.
What a hand touched is taken from the estimator's own body where Bind Character noted it (hand_touch): a hand that lay
on that body is laid on the character's, also where the character is thinner and the hand would hover. Shoulder and
elbow cannot turn the hand, so for that the wrist gets 3 angles more. Without the note a hand counts as touching when
the motion puts it on or into the character.
The mesh can be a double-walled shell, so normals cannot tell inside from outside. The bind mesh is voxelised, the
outside is flood-filled, and the solid without the arms is read through inverse skinning.
"""
import json
import struct

import numpy as np
from scipy import ndimage
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.linalg import solveh_banded
from scipy.sparse import diags, identity
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .arm_weight_blend import _subtree
from .contact_ik import _tracks
from .glb import read_accessor, read_glb_bytes
from .hand_fit import HAND_NODE_KEY
from .hand_touch import FAR_MM, TOUCH_KEY
from .neck_weight_blend import _rows

# MHR skin indices. Skin indices from 127 on are the finger joints fitted to the character's own hands.
ARMS = {"left": dict(clavicle=38, shoulder=39, elbow=40, twist=41, wrist=42), "right": dict(clavicle=74, shoulder=75, elbow=76, twist=77, wrist=78)}
MHR_JOINTS = 127
VOXEL = .004
PLUG = 5  # voxels; the outside does not get into the body through gaps narrower than twice this
UPPER, LOWER, HAND = range(3)
UPPER_FROM = .45  # share of the upper arm next to the shoulder that is never tested: the armpit always touches
ARM_POINTS, BODY_POINTS = 150, 20000  # sample points per arm part, and of the body surface used to find the way back to the bind pose
MARGIN = (.004, .004, 0.)  # upper arm, forearm, hand
SOFT_ARMPIT = .03  # allowed overlap of flesh and sleeve next to the armpit, falling to 0 at the elbow
CONTACT, TOUCH, PIN = .01, .3, 4.  # a hand closer than CONTACT counts as touching
LAMBDA, KAPPA, MU, NU = 1., .002, 6., 60.  # MU and NU for 24 fps; depths in the cost are in centimetres, angles in radians
WEIGHT = np.array([1., 1., 1., 1.5, 1., 1., 1.])  # shoulder, elbow, wrist
MAX_TURN, MAX_STEP, MAX_ITERATIONS = 1., .2, 30
MAX_WRIST = .6
TOUCH_EASE = 2  # frames at 24 fps: a hand is led to the body and away from it over about four times this
CM = 100.


def _world(local_t, local_r, parent, scale):
    """World matrices (turn and size) and positions of every node at every keyframe. scale: the fixed one of every node"""
    count, nodes = local_t.shape[:2]
    rot, pos, done = np.zeros((count, nodes, 3, 3)), np.zeros((count, nodes, 3)), np.zeros(nodes, bool)

    def visit(i):
        if done[i]:
            return
        r, p = Rotation.from_quat(local_r[:, i]).as_matrix() * scale[i], parent[i]
        if p < 0:
            rot[:, i], pos[:, i] = r, local_t[:, i]
        else:
            visit(p)
            rot[:, i] = rot[:, p] @ r
            pos[:, i] = pos[:, p] + np.einsum("fij,fj->fi", rot[:, p], local_t[:, i])
        done[i] = True

    for i in range(nodes):
        visit(i)
    return rot, pos


def _signed_distance(mask, voxel):
    d = ndimage.distance_transform_edt(~mask) - ndimage.distance_transform_edt(mask)
    return ndimage.gaussian_filter((d - np.sign(d) * .5) * voxel, .7).astype(np.float32)


class _Body:
    """Signed distance (negative inside) to the bind-pose body without its arms, and which vertices lie on the outer wall.

    Needs triangles no larger than about two voxels, which generated characters have by far; larger ones leave holes."""

    def __init__(self, vertices, faces, arm_weight, voxel=VOXEL):
        corners, weights = vertices[faces], arm_weight[faces]
        pairs = ((0, 1), (1, 2), (2, 0))
        points = np.concatenate([vertices, corners.mean(1)] + [corners[:, p].mean(1) for p in pairs])
        arm = np.concatenate([arm_weight, weights.mean(1)] + [weights[:, p].mean(1) for p in pairs])
        self.low, self.voxel = points.min(0) - (PLUG + 2) * voxel, voxel
        shape = np.ceil((points.max(0) + (PLUG + 2) * voxel - self.low) / voxel).astype(int)
        cells = np.ravel_multi_index(np.floor((points - self.low) / voxel).astype(int).T, shape)
        count = np.bincount(cells, minlength=shape.prod())
        shell = (count > 0).reshape(shape)
        arm_share = (np.bincount(cells, arm, minlength=shape.prod()) / np.maximum(count, 1)).reshape(shape)
        labels, _ = ndimage.label(~ndimage.binary_dilation(shell, iterations=PLUG))  # clothes are open at the hem: no way in there
        solid = ~ndimage.binary_dilation(labels == labels[0, 0, 0], iterations=PLUG + 1, mask=~shell)
        nearest = ndimage.distance_transform_edt(~shell, return_distances=False, return_indices=True)
        body = solid & (arm_share[tuple(nearest)] < .5)
        self.outer = self._sample(_signed_distance(solid, voxel), vertices) > -.003
        self.distance = _signed_distance(body, voxel)
        self.gradient = np.gradient(self.distance, voxel)

    def _sample(self, grid, points):
        return ndimage.map_coordinates(grid, ((points - self.low) / self.voxel - .5).T, order=1, mode="nearest")

    def __call__(self, points):
        return self._sample(self.distance, points), np.stack([self._sample(g, points) for g in self.gradient], 1)


class _Character:
    def __init__(self, data):
        document, binary = read_glb_bytes(data)
        prim = document["meshes"][0]["primitives"][0]
        a = prim["attributes"]
        vertices = read_accessor(document, binary, a["POSITION"]).astype(np.float64)
        faces = read_accessor(document, binary, prim["indices"]).astype(np.int64).reshape(-1, 3)
        joints, weights = _rows(document, binary, a)
        weights = weights / weights.sum(1, keepdims=True)
        skin = document["skins"][0]
        self.nodes = skin["joints"]
        slot = {n: j for j, n in enumerate(self.nodes)}
        up = {c: i for i, n in enumerate(document["nodes"]) for c in n.get("children", [])}
        parents = [slot.get(up.get(n), -1) for n in self.nodes]
        self.ibm = read_accessor(document, binary, skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1).astype(np.float64)
        bind = np.linalg.inv(self.ibm)[:, :3, 3]

        def share(slots):
            return (weights * np.isin(joints, list(slots))).sum(1)

        arm = {s: share(_subtree(parents, c["shoulder"])) for s, c in ARMS.items()}
        self.body = _Body(vertices, faces, sum(arm.values()))
        random = np.random.default_rng(0)
        self.points, self.seen, self.hands = {}, {}, {}
        names = {document["nodes"][n].get("name"): j for j, n in enumerate(self.nodes)}
        fitted = {names.get(document["nodes"][n].get("extras", {}).get(HAND_NODE_KEY, {}).get("fit_of")): j for j, n in enumerate(self.nodes)}
        noted = document["animations"][0].get("extras", {}).get(TOUCH_KEY) or {}
        for side, c in ARMS.items():
            fitted_fingers = [j for j in _subtree(parents, c["twist"]) if j >= MHR_JOINTS]
            lower, hand = share(_subtree(parents, c["elbow"])), share(set(_subtree(parents, c["wrist"])) | set(fitted_fingers))
            bone = bind[c["elbow"]] - bind[c["shoulder"]]
            along = (vertices - bind[c["shoulder"]]) @ bone / (bone @ bone)
            part = np.full(len(vertices), -1)
            part[(arm[side] > .9) & (lower < .5) & (along > UPPER_FROM)] = UPPER
            part[(lower >= .5) & (hand < .5)] = LOWER
            part[hand >= .5] = HAND
            part[~self.body.outer] = -1
            pick = np.concatenate([random.permutation(np.flatnonzero(part == k))[:ARM_POINTS] for k in (UPPER, LOWER, HAND)])
            soft = SOFT_ARMPIT * (1 - np.clip(along[pick], UPPER_FROM, 1)) / (1 - UPPER_FROM)
            self.points[side] = (self._bind(vertices, joints, weights, pick), part[pick], np.array(MARGIN)[part[pick]] - np.where(part[pick] == UPPER, soft, 0))
            if side in noted and (hand >= .5).any():
                # the skin moves with the joints fitted into the character's own hand; each lies some way below that skin
                slots = np.array([fitted.get(j, j) for j in noted[side]["joints"]])
                self.seen[side] = slots, np.asarray(noted[side]["mm"], float) / 1000, cKDTree(vertices[hand >= .5]).query(bind[slots])[0]
                # the hand turns about the joint it hangs on: the fitted copy of the wrist where the character has one
                copies = [j for j, n in enumerate(self.nodes) if document["nodes"][n].get("extras", {}).get(HAND_NODE_KEY, {}).get("copy_of")
                          == document["nodes"][self.nodes[c["wrist"]]].get("name")]
                self.hands[side] = copies[0] if copies else c["wrist"]
        surface = np.flatnonzero(sum(arm.values()) < .05)
        self.surface = self._bind(vertices, joints, weights, surface[::max(1, len(surface) // BODY_POINTS)])

    @staticmethod
    def _bind(vertices, joints, weights, index):
        return vertices[index], joints[index], weights[index]

    def pose(self, skin_matrices, rows):
        vertices, joints, weights = rows
        blend = np.einsum("nk,nkij->nij", weights, skin_matrices[joints])
        return np.einsum("nij,nj->ni", blend[:, :, :3], vertices) + blend[:, :, 3], blend


class _Arm:
    """One arm in one frame: joint positions, the frames the correction is written in and its sample points."""

    def __init__(self, points, part, margin, shoulder, elbow, wrist, clavicle_rotation, hinge, seen=None):
        """seen: None, or (hand joints, how far each should be from the body, how much each lay on the estimator's body,
        how strongly it is led there, centre the hand turns about, axes of the frame that turn is written in)"""
        self.points, self.part, self.margin, self.lower, self.seen = points, part, margin, part != UPPER, seen
        self.shoulder, self.elbow, self.wrist, self.clavicle, self.hinge = shoulder, elbow, wrist, clavicle_rotation, hinge
        upper, fore = elbow - shoulder, wrist - elbow
        flexion = np.arctan2(np.cross(upper, fore) @ hinge, upper @ fore)
        self.bend_range = min(0., .03 - flexion), max(0., 2.6 - flexion)  # never bend the elbow backwards
        self.touch = 0.

    def place(self, x, points, lower, held):
        """Points after the correction, and their derivative by it (n, 3, 7). held: the points that turn with the wrist"""
        turn = self.clavicle @ Rotation.from_rotvec(x[:3]).as_matrix() @ self.clavicle.T
        bend = Rotation.from_rotvec(x[3] * self.hinge).as_matrix()
        if self.seen is not None:
            centre, axes = self.seen[4:]
            points = np.where(held[:, None], centre + (points - centre) @ (axes @ Rotation.from_rotvec(x[4:]).as_matrix() @ axes.T).T, points)
        bent = np.where(lower[:, None], self.elbow + (points - self.elbow) @ bend.T, points)
        placed = self.shoulder + (bent - self.shoulder) @ turn.T
        elbow = self.shoulder + turn @ (self.elbow - self.shoulder)
        columns = [np.cross(self.clavicle[:, k], placed - self.shoulder) for k in range(3)]
        columns.append(np.where(lower[:, None], np.cross(turn @ self.hinge, placed - elbow), 0.))
        if self.seen is None:
            columns += [np.zeros_like(placed)] * 3
        else:
            about = self.shoulder + turn @ (self.elbow + bend @ (centre - self.elbow) - self.shoulder)
            columns += [np.where(held[:, None], np.cross(turn @ bend @ axes[:, k], placed - about), 0.) for k in range(3)]
        return placed, np.stack(columns, 2)

    def remember_touch(self, depth, normal):
        self.hand = self.part == HAND
        if not self.hand.any():
            return
        nearest = np.flatnonzero(self.hand)[depth[self.hand].argmin()]
        self.touch = float(np.clip((CONTACT - depth[nearest]) / CONTACT, 0, 1))
        self.gap, self.normal = depth[self.hand] - min(0., depth[nearest]), normal[nearest]


def _distance(body, tree, blend, points):
    """Signed distance of posed points to the posed body and the outward direction there."""
    near = blend[tree.query(points)[1]]
    inverse = np.linalg.inv(near[:, :, :3])
    d, gradient = body(np.einsum("nij,nj->ni", inverse, points - near[:, :, 3]))
    normal = np.einsum("nji,nj->ni", inverse, gradient)
    return d, normal / np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-9)


def _frame_terms(arm, x, body, frame):
    """Cost, Gauss-Newton matrix, downhill direction and deepest point of one arm in one frame."""
    p, jacobian = arm.place(x, arm.points, arm.lower, arm.part == HAND)
    led = arm.seen is not None and arm.seen[3].any()
    if not led:
        jacobian[:, :, 4:] = 0  # the wrist only turns to lay the hand somewhere, never to get it out of the body
    d, normal = _distance(body, *frame, p)
    miss = np.zeros(2)
    if led:
        joints, wanted, lay, ease = arm.seen[:4]
        every = np.ones(len(joints), bool)
        q, joint_jacobian = arm.place(x, joints, every, every)
        joint_d, joint_normal = _distance(body, *frame, q)
        short = np.where(arm.open, np.maximum(arm.aim - joint_d, 0), arm.aim - joint_d)
        miss = np.array([lay @ np.abs(np.where(arm.open, np.maximum(wanted - joint_d, 0), wanted - joint_d)), lay.sum()])
    elif arm.seen is None and not x.any():
        arm.remember_touch(d, normal)
    H, g, cost = np.zeros((7, 7)), np.zeros(7), 0.

    def add(J, residual, weight):  # residual falls by J dx
        nonlocal H, g, cost
        H, g, cost = H + weight * J.T @ J, g + weight * J.T @ residual, cost + weight * residual @ residual

    inside = (arm.margin - d) * CM
    hit = inside > 0
    add(np.einsum("ni,nik->nk", normal[hit], jacobian[hit]) * CM, inside[hit], 1 / len(p))
    wrist, J = arm.place(x, arm.wrist[None], np.ones(1, bool), np.zeros(1, bool))
    J, moved = J[0] * CM, (arm.wrist - wrist[0]) * CM
    add(J, moved, KAPPA)
    if arm.touch > 0:
        slide = np.eye(3) - np.outer(arm.normal, arm.normal)
        add(slide @ J, slide @ moved, KAPPA * PIN * arm.touch)
        if arm.seen is None:
            add(np.einsum("ni,nik->nk", normal[arm.hand], jacobian[arm.hand]) * CM, (arm.gap - d[arm.hand]) * CM, TOUCH * arm.touch / arm.hand.sum())
        else:
            root = np.sqrt(ease)
            add(np.einsum("ni,nik->nk", joint_normal, joint_jacobian) * CM * root[:, None], short * CM * root, TOUCH / len(ease))
    return cost, H, g, max(0., -float(d.min())), miss


def _lead(arms, body, frames):
    """Where the joints of the hand are led in every frame: to their place while the hand lies on the body, and before and after that step by step from where the motion has them.
    Distances were noted up to FAR_MM: of such a joint it is only known that it is no nearer (open), and it follows the others"""
    led = [f for f, arm in enumerate(arms) if arm.seen is not None and arm.seen[3].any()]
    on = np.array([f for f in led if arms[f].seen[2].any()], int)
    for f in led:
        arm = arms[f]
        arm.from_d, normal = _distance(body, *frames[f], arm.seen[0])
        arm.touch, arm.normal = float(arm.seen[3].max()), normal[arm.seen[3].argmax()]
        arm.open = arm.seen[1] >= FAR_MM / 1000
        arm.way = arm.seen[1] - arm.from_d
    for f in led:
        arm = arms[f]
        if len(on) and not arm.seen[2].any():  # on the way: the notes tell of the place it goes to or comes from
            there = arms[on[np.abs(on - f).argmin()]]
            arm.open, arm.way = there.open, there.way
        arm.aim = np.where(arm.open, np.minimum(arm.from_d, FAR_MM / 1000), arm.from_d + arm.seen[3] * arm.way)


def _solve(arms, body, frames, fps, check):
    """Corrections (frames, 7) for one arm, its deepest point and how far the hand joints that lay on the body are from their place, each before and after."""
    n = len(arms)
    first, second = diags([-1., 1.], [0, 1], (max(n - 1, 0), n)), diags([1., -2., 1.], [0, 1, 2], (max(n - 2, 0), n))
    smooth = (MU * (fps / 24) ** 2 * first.T @ first + NU * (fps / 24) ** 4 * second.T @ second + LAMBDA * identity(n)).tocsr()
    size = len(WEIGHT)
    high = np.tile(np.r_[[MAX_TURN] * 4, [MAX_WRIST] * 3], (n, 1))
    low = -high
    low[:, 3], high[:, 3] = np.array([a.bend_range for a in arms]).T
    low[:, 4:][[a.seen is None for a in arms]] = high[:, 4:][[a.seen is None for a in arms]] = 0
    x, best, damping, deepest, miss = np.zeros((n, size)), None, 1., None, None
    _lead(arms, body, frames)
    for _ in range(MAX_ITERATIONS):
        check()
        terms = [_frame_terms(arm, x[f], body, frames[f]) for f, arm in enumerate(arms)]
        pull = smooth @ x * WEIGHT
        total = sum(t[0] for t in terms) + (x * pull).sum()
        deepest = deepest or [max(t[3] for t in terms)] * 2
        miss = miss or [sum(t[4] for t in terms)] * 2
        if deepest[0] == 0 and not any(t[2].any() for t in terms):
            break
        if best is None or total <= best[0] * 1.0001:
            best, damping, deepest[1], miss[1] = (total, x, terms, pull), max(damping / 2, 1e-3), max(t[3] for t in terms), sum(t[4] for t in terms)
        else:  # worse: go back and damp more
            damping *= 4
            if damping > 1e4:
                break
        _, x, terms, pull = best
        band = np.zeros((2 * size + 1, size * n))  # lower bands: inside a frame, and one and two frames on
        for f, (_, H, _, _, _) in enumerate(terms):
            for row in range(size):
                for col in range(row + 1):
                    band[row - col, size * f + col] = H[row, col]
        for k in range(3):
            band[k * size, :size * (n - k)] += (smooth.diagonal(k)[:, None] * WEIGHT).ravel()
        band[0] += damping
        step = solveh_banded(band, (np.stack([t[2] for t in terms]) - pull).ravel(), lower=True).reshape(n, size)
        if np.abs(step).max() < 2e-3:
            break
        x = np.clip(x + np.clip(step, -MAX_STEP, MAX_STEP), low, high)
    return (best[1] if best else x), deepest, miss


def apply_arm_clearance(data, check=lambda: None):
    """Return (new GLB bytes, report) for an animated MHR GLB given as bytes. ``check`` is called now and then and may raise to cancel."""
    character = _Character(data)
    raw = bytearray(data)
    n_json = struct.unpack("<I", raw[12:16])[0]
    document = json.loads(raw[20:20 + n_json])
    times, local_t, local_r, parent, channels = _tracks(raw, document, 20 + n_json + 8)
    fps = 1 / float(np.median(np.diff(times)))
    rot, pos = _world(local_t, local_r, parent, np.array([n.get("scale", [1, 1, 1]) for n in document["nodes"]], float))
    led, spread = {}, max(1, round(TOUCH_EASE * fps / 24))
    for side, (_, distance, below_skin) in character.seen.items():
        if len(distance) != len(times):  # notes of another clip are of no use
            continue
        # one joint on the body puts the hand there: its other joints keep their distance to it as well
        lay = np.tile(np.clip(1 - (distance - below_skin) / CONTACT, 0, 1).max(1, keepdims=True), distance.shape[1])
        ease = gaussian_filter1d(maximum_filter1d(lay, 4 * spread + 1, axis=0, mode="nearest"), spread, axis=0, mode="nearest")
        led[side] = np.maximum(distance, below_skin), lay, np.where(ease > .01, ease, 0)
    frames, arms = [], {side: [] for side in ARMS}
    for f in range(len(times)):
        check()
        world = np.concatenate([rot[f, character.nodes], pos[f, character.nodes, :, None]], 2)
        skin = world @ character.ibm
        surface, blend = character.pose(skin, character.surface)
        frames.append((cKDTree(surface), blend))
        for side, c in ARMS.items():
            rows, part, margin = character.points[side]
            shoulder, elbow, wrist = (world[c[k], :, 3] for k in ("shoulder", "elbow", "wrist"))
            seen = None
            if side in led:
                wanted, lay, ease = led[side]
                axes = world[c["twist"], :, :3]
                seen = world[character.seen[side][0], :, 3], wanted[f], lay[f], ease[f], world[character.hands[side], :, 3], axes / np.linalg.norm(axes, axis=0)
            arms[side].append(_Arm(character.pose(skin, rows)[0], part, margin, shoulder, elbow, wrist, world[c["clavicle"], :, :3], world[c["shoulder"], :, 2], seen))
    report = {}
    for side, c in ARMS.items():
        x, deepest, miss = _solve(arms[side], character.body, frames, fps, check)
        report[side] = {"corrected_frames": int((np.linalg.norm(x, axis=1) > np.radians(.5)).sum()),
                        "max_shoulder_turn_deg": round(float(np.degrees(np.linalg.norm(x[:, :3], axis=1).max())), 1),
                        "max_elbow_change_deg": round(float(np.degrees(np.abs(x[:, 3]).max())), 1),
                        "max_wrist_turn_deg": round(float(np.degrees(np.linalg.norm(x[:, 4:], axis=1).max())), 1),
                        "deepest_point_mm": {"before": round(deepest[0] * 1000, 1), "after": round(deepest[1] * 1000, 1)}}
        if side in led:
            before, after = (round(float(m[0] / max(m[1], 1e-9) * 1000), 1) for m in miss)
            report[side]["hand_touch"] = {"frames": sum(bool(a.seen[2].any()) for a in arms[side]), "miss_mm": {"before": before, "after": after}}
        for joint, turn in (("shoulder", x[:, :3]), ("elbow", x[:, 3:4] * [0., 0., 1.]), ("wrist", x[:, 4:])):
            changed = np.linalg.norm(turn, axis=1) > 1e-5
            if not changed.any():
                continue
            node = character.nodes[c[joint]]
            offset, count, components = channels[(node, "rotation")]
            q = local_r[:, node].copy()
            q[changed] = (Rotation.from_rotvec(turn[changed]) * Rotation.from_quat(q[changed])).as_quat()
            for f in range(1, count):
                if q[f] @ q[f - 1] < 0:
                    q[f] = -q[f]
            raw[offset:offset + 4 * count * components] = q.astype(np.float32).tobytes()
    return bytes(raw), report
