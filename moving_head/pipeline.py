"""The moving head from start to end: fit the face, follow a clip, build and finish the face, grow the hair.

Everything except the face detector runs on the CPU. The steps hand files to each other in two folders:

    head/   first/                 head mesh of the bound character, its GNM fit, the fit to the portraits
            bent.glb, bent.npz     the generated head bent to the portraits
            worn.glb               the same before its glasses were levelled, only for a character with glasses
            bent_hair.glb          the same with its hair on the head bone
    work/   build/                 the new face with its textures
"""

import logging
from pathlib import Path
import shutil

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rn

from . import gnm
from .clip_fit import TONGUE, fit_clip, fit_tongue
from .cornea import add_cornea
from .export_face import export_face
from .eye_white import tone_eye_white
from .face_build import build_face
from .fit_shape import fit_shape
from .glasses import level, put_on, take_off, worn  # noqa: F401
from .glb_edit import accessor, load
from .hair_labels import bind_hair
from .head_mesh import head_mesh
from .head_tilt import LEVEL_KEY, head_turns, hold_head, rigid_marks
from .lid_colour import colour_lids
from .lip_colour import colour_lips
from .long_hair import larger_cameras, long_hair, standing_figure  # noqa: F401
from .mouth_light import light_mouth
from .photo_fit import photo_fit
from .photo_hair import photo_hair
from .portrait_hair import NoHair
from .surface_fix import fix_surface
from .tidy import tidy
from .tooth_colour import colour_teeth
from .warp_head import warp_head
from .wrinkles import add_wrinkles

FACE_VIEWS = ("front", "right", "left")
# A broad grin that bares the upper teeth, as shares of GNM's own named expressions (left and right alike).
GRIN = {"lip_corner_puller": 0.7, "lip_stretcher": 0.5, "upper_lip_raiser": 1.0, "lower_lip_depressor": 0.5}
GAZE_FACE_PX = 200  # the gaze is followed only when the face is at least this tall in the clip


UNSURE = 0.05  # of the height of the face: the detector always answers, but where there is no face it is unsure by 0.14 and more, on a face by less than 0.01
AWAY = 24  # frames of a 24 fps clip: a face that is away longer goes to rest meanwhile


class NoFace(RuntimeError):
    pass


def same_face(last, xy, gap, away=AWAY):
    """Whether landmarks found `gap` frames after the last ones can belong to the same face"""
    size, now = np.ptp(last, axis=0)[1], np.ptp(xy, axis=0)[1]
    apart = np.linalg.norm((xy.min(0) + xy.max(0) - last.min(0) - last.max(0)) / 2)
    return gap >= away or (0.5 < now / size < 2 and apart < size * (1 + 4 * gap / away))


def look(detector, image, near=None, gap=1, away=AWAY):
    """What the detector finds, or None. near: landmarks of the same face `gap` frames before"""
    image = np.ascontiguousarray(image)
    sure = lambda f: f is not None and np.median(f["sig"]) < UNSURE * np.ptp(f["xy"], axis=0)[1] and (near is None or same_face(near, f["xy"], gap, away))
    found = detector(image, near) if near is not None else None
    if not sure(found):  # first picture, or the face moved out of reach
        found = detector(image)
    return found if sure(found) else None


def detect(detector, image, what):
    found = look(detector, image)
    if found is None:
        raise NoFace(f"No face was found in {what}.")
    return found


def bridge_missing(values, seen, away=AWAY):
    """(T, ...) relative to rest: frames without a face go evenly from the last seen one to the next; when the face is away for long it rests meanwhile"""
    out, known = values.copy(), np.flatnonzero(seen)
    for a, b in zip(np.r_[-1, known], np.r_[known, len(values)]):
        k = np.arange(a + 1, b)
        if not len(k):
            continue
        before, after = values[a if a >= 0 else b], values[b if b < len(values) else a]
        x = ((k - a) / (b - a)).reshape(-1, *[1] * (values.ndim - 1))
        level = before + (after - before) * x
        if len(k) > away:
            left = np.minimum(k - a if a >= 0 else np.inf, b - k if b < len(values) else np.inf)
            share = np.clip(1 - left / (away / 2), 0, 1).reshape(x.shape)
            level = np.where(left.reshape(x.shape) == k.reshape(x.shape) - a, before, after) * share**2 * (3 - 2 * share)
        out[k] = level
    return out


def fit_head(glb, folder, portraits, detector, models, hair_length=None, glasses=None):
    """Fit the GNM head to the bound character and to its portraits, and bend the generated head to the portraits.
    hair_length: from long_hair, how far down long hair reaches; glasses: from take_off, the portraits are then without them"""
    folder = Path(folder)
    first = folder / "first"
    first.mkdir(parents=True, exist_ok=True)
    head_mesh(str(glb), str(first))
    found = [
        detect(detector, np.asarray(Image.open(first / f"char_{kind}.png").convert("RGB")), f"the {kind} picture of the character's head")
        for kind in ("tex", "geo")
    ]
    np.savez(first / "landmarks.npz", **{k: np.stack([f[k] for f in found]) for k in ("xy", "sig", "idn", "exp", "rot")})
    report = {"surface": fit_shape(str(first), str(models))}
    marks = {n: detect(detector, portraits[n], f"the {n} portrait") for n in FACE_VIEWS}
    report["portraits"] = photo_fit(portraits, marks, str(first), str(models))
    build_face(str(glb), str(first), str(models))
    warp_head(str(glb), str(first), str(folder / "bent.glb"))
    if glasses:
        (folder / "bent.glb").rename(folder / "worn.glb")
        report["glasses"] = level(str(folder / "worn.glb"), str(first), glasses, str(folder / "bent.npz"), str(models), str(folder / "bent.glb"))
    bind_hair(str(folder / "bent.glb"), str(first), str(folder / "bent_hair.glb"), hair_length)
    return report


def follow_face(frames, head, detector, models, progress=None, rest=None, fps=None):
    """Expression and gaze of every clip frame, relative to rest: the picture `rest` of the same person, or the median of the first five frames.
    fps: frame rate of the clip; without it that of the motion video"""
    away = round(AWAY * (fps or 24) / 24)
    head = Path(head)
    found, last = [], None
    for i, frame in enumerate(frames):
        found.append(look(detector, frame) if last is None else look(detector, frame, found[last]["xy"], i - last, away))
        last = last if found[i] is None else i
        if progress:
            progress(i + 1, len(frames))
    seen = np.array([f is not None for f in found])
    if seen.sum() < max(1, len(frames) / 2):
        raise NoFace(f"A face was found in only {seen.sum()} of {len(frames)} frames of the face video. Use a video that shows the face, or a close-up of the same length.")
    missing, known = np.flatnonzero(~seen).tolist(), np.flatnonzero(seen)
    if missing:
        logging.getLogger("MeRiTA").warning("No face was found in %d of %d frames of the face video; the expression is bridged there.", len(missing), len(frames))
        found = [found[known[np.abs(known - i).argmin()]] for i in range(len(frames))]  # stands in until the frames around it are fitted
    height = float(np.median([np.ptp(f["xy"], axis=0)[1] for f in found]))
    lead = 0
    if rest is not None:  # the picture, brought to the size of the face in the video, stands in for the five frames of rest
        calm = detect(detector, rest, "the rest picture")
        size = height / np.ptp(calm["xy"], axis=0)[1]
        lead = 5
        found = [{**calm, "xy": calm["xy"] * size, "sig": calm["sig"] * size}] * lead + found
    clip = {k: np.stack([f[k] for f in found]) for k in ("xy", "sig", "exp", "rot")}
    character = str(head / "first/photo_fit.npz"), str(head / "first/groups.npz"), str(models)
    fitted = fit_clip(clip, *character, lips=3.0, brows=5.0, prior=1.5)
    expression = fitted["exp"].astype("f8")
    expression -= np.median(expression[:5], 0)
    expression[:, TONGUE] = fit_tongue(clip, fitted["head"], expression, *character)
    gaze = clip["rot"][:, 2:4].astype("f8")
    lids = lid_opening(clip["xy"], expression, head, models)
    if height < GAZE_FACE_PX:
        gaze[:] = 0
    else:
        for eye in range(2):
            gaze[:, eye] = (Rn.from_rotvec(np.median(gaze[:5, eye], 0)).inv() * Rn.from_rotvec(gaze[:, eye])).as_rotvec()
        gaze = bridge_blinks(gaze, lids.min(1))
    motion = {"fps": fps or 0, **{k: bridge_missing(v[lead:], seen, away).astype("f4") for k, v in (("expression", expression), ("gaze", gaze), ("lids", lids - 1))}}
    motion["lids"] += 1
    motion["head"] = actor_turns(clip["xy"][lead:], clip["sig"][lead:], np.median([f["idn"] for f in found[lead:]], 0), models)
    motion["head"][~seen] = np.nan
    return motion, {"frames": len(frames), "face_height_px": round(height), "gaze_followed": height >= GAZE_FACE_PX, "rest": "picture" if lead else "first five frames", "frames_without_a_face": missing}


def actor_turns(xy, sigma, identity, models):
    """(T, 3) turn of the actor's head in every frame, measured with the head shape of the actor and not of the character"""
    shape, marks = gnm.shape(models), gnm.landmark_indices(models)
    v, f = shape(identity, np.zeros(383)), shape.triangles
    use = rigid_marks(shape.groups, marks)
    corners = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    normals = np.zeros_like(v)
    for k in range(3):
        np.add.at(normals, f[:, k], corners)
    normals = normals[marks[use]]
    return head_turns(xy[:, use], sigma[:, use], v[marks[use]], normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)).astype("f4")


def lid_opening(xy, expression, head, models):
    """(T, 2) how far the marks on the lids of each eye are apart in every frame, 1 = as at rest, with the movement of the head taken out."""
    shape, marks = gnm.shape(models), gnm.landmark_indices(models)
    with np.load(head / "first/groups.npz") as z:
        groups = dict(z)
    v = np.load(head / "first/photo_fit.npz")["v"].astype(float)
    rest = v[marks]
    skin = groups["skin_exterior"][marks] & ~groups["eyes"][marks]
    moved = np.linalg.norm(np.einsum("tk,kna->tna", expression, shape.expression_basis[:, marks]), axis=2)
    steady = skin & (np.percentile(moved, 95, axis=0) < 0.0025)
    if steady.sum() < 8:
        return np.ones((len(xy), 2))
    base = np.c_[rest[steady], np.ones(steady.sum())]
    pose = [np.linalg.lstsq(base, frame[steady].astype(float), rcond=None)[0] for frame in xy]
    gap = np.zeros((len(xy), 2))
    for e, name in enumerate(("left_eye", "right_eye")):
        centre = v[groups[name] & groups["irises"]].mean(0)
        near = skin & (np.abs(rest[:, 0] - centre[0]) < 0.006) & (np.abs(rest[:, 1] - centre[1]) < 0.02)
        upper, lower = np.flatnonzero(near & (rest[:, 1] > centre[1])), np.flatnonzero(near & (rest[:, 1] <= centre[1]))
        if len(upper) < 3 or len(lower) < 3:
            return np.ones((len(xy), 2))
        upper, lower = upper[np.argsort(rest[upper, 1])[:3]], lower[np.argsort(-rest[lower, 1])[:3]]
        offset = (rest[upper].mean(0) - rest[lower].mean(0))[[0, 2]]
        for t, m in enumerate(pose):
            size = np.linalg.norm(m[1])
            up = m[1] / size
            gap[t, e] = ((xy[t, upper].mean(0) - xy[t, lower].mean(0)) @ up - offset @ m[[0, 2]] @ up) / size
    return gap / np.median(gap[:5], 0)


def bridge_blinks(gaze, opening):
    """The detector guesses the gaze behind closed lids: where a lid is less than half open, bridge it from the frames around."""
    shut = opening < 0.5
    shut |= np.r_[shut[1:], False] & (opening < 0.8)
    shut |= np.r_[False, shut[:-1]] & (opening < 0.8)
    good, out = np.flatnonzero(~shut), gaze.copy()
    if not len(good):
        return out
    for t in np.flatnonzero(shut):
        before, after = good[good < t], good[good > t]
        if not len(before) or not len(after):
            out[t] = gaze[after[0] if len(after) else before[-1]]
            continue
        a, b = before[-1], after[0]
        for eye in range(2):
            ra, rb = Rn.from_rotvec(gaze[a, eye]), Rn.from_rotvec(gaze[b, eye])
            out[t, eye] = (Rn.from_rotvec((rb * ra.inv()).as_rotvec() * (t - a) / (b - a)) * ra).as_rotvec()
    return out


def pull_to_photo(bent, first, build):
    """The portrait shape as the start of the final build, pulled onto the generated surface only near the seam."""
    with np.load(first / "groups.npz") as z:
        groups = dict(z)
    np.savez(build / "groups.npz", **groups)
    shutil.copyfile(first / "landmarks.npz", build / "landmarks.npz")
    mesh, warp = np.load(build / "char.npz"), np.load(bent)
    v = warp["v"]
    face = np.flatnonzero(groups["hockey_mask"] & groups["skin_exterior"] & ~groups["mouth_sock"] & ~groups["eye_sockets"])
    rest = np.flatnonzero(groups["skin_exterior"] & ~groups["hockey_mask"])
    seam = cKDTree(v[rest]).query(v[face])[0]
    distance, j = cKDTree(mesh["v"]).query(v[face])
    n = mesh["N"][j]
    x = np.clip((seam - 0.006) / 0.018, 0, 1)
    share = (1 - x**2 * (3 - 2 * x))[:, None]
    target = v[face] + ((mesh["v"][j] - v[face]) * n).sum(1, keepdims=True) * n * share
    np.savez(
        build / "fit.npz",
        v=v,
        s=warp["s"],
        R=warp["R"],
        t=warp["t"],
        face=face,
        q=target,
        n=n,
        dd=np.where((seam > 0.024) | (distance < 0.006), 0.0, distance),
    )


def animation_clock(glb):
    """(frames, frames per second, frame where the motion video begins or None when the file does not tell)"""
    d, b = load(str(glb))
    animation = d["animations"][0]
    times = max((accessor(d, b, s["input"]).ravel() for s in animation["samplers"]), key=len)
    fps = float(1 / np.median(np.diff(times))) if len(times) > 1 else 24.0
    return len(times), fps, animation.get("extras", {}).get("merita_first_motion_frame")


def motion_level(glb):
    """3x3, the turn that levelled the motion, or None when the file does not tell"""
    level = load(str(glb))[0]["animations"][0].get("extras", {}).get(LEVEL_KEY)
    return None if level is None else np.reshape(level, (3, 3))


def fit_time(motion, fps):
    """The face motion at the frame rate of the animation. A clip with a frame rate of its own is a video of its own"""
    own = float(motion.get("fps") or 0)
    count = len(motion["expression"])
    if not own or count < 2 or abs(own / fps - 1) < 0.002:
        return motion
    at = np.arange(int((count - 1) * fps / own + 1e-6) + 1) * own / fps
    k = np.minimum(at.astype(int), count - 2)
    x = at - k
    mix = lambda v: (v[k] + (v[k + 1] - v[k]) * x.reshape(-1, *[1] * (v.ndim - 1))).astype(v.dtype)
    return {**{k: mix(v) for k, v in motion.items() if k != "fps"}, "fps": fps}


def place_clip(count, frames, begin):
    """(animation frame of the first clip frame, clip frames that are used). begin: from animation_clock"""
    if begin is None:  # the motion video is the end of the animation
        if count > frames:
            raise ValueError(f"The face video has {count} frames but the animation only {frames}.")
        return frames - count, count
    room = frames - begin
    if count != room:
        logging.getLogger("MeRiTA").warning(
            "The face video has %d frames and the motion video %d. Both start together; %s.",
            count,
            room,
            "the rest of the face video is left out" if count > room else "after its end the face goes to rest",
        )
    return begin, min(count, room)


def grin(models):
    """GRIN in the expression numbers of the fit, relative to rest: this row places the teeth of every character."""
    named, basis = gnm.shape(models, gnm.SHAPE_OPENXR), gnm.shape(models).expression_basis
    wanted = sum(share * named.expression_basis[named.expression_names.index(f"{name}_{side}")].astype(float) for name, share in GRIN.items() for side in "lr")
    basis = basis.reshape(len(basis), -1).astype(float)
    square = basis @ basis.T
    calm = 1e-3 * np.trace(square) / len(square) * np.eye(len(square))  # keeps the numbers small where many of them could do the same
    return np.linalg.solve(square + calm, basis @ wanted.ravel()).astype(np.float32)


def plain_portraits(head, models, portraits, colours, hair=None):
    """Portraits without the light of their picture. head: folder of the fitted head, or None for pictures that it was not fitted to; colours: their base colours; hair: masks, or None when it is tied back"""
    from .skin_light import eyes_in_portraits, take_out_light

    eyes = {}
    if head is not None:
        first = Path(head) / "first"
        with np.load(first / "photo_fit.npz") as fit, np.load(first / "groups.npz") as groups:
            eyes = eyes_in_portraits(dict(fit), dict(groups), gnm.shape(models).triangles)
    return take_out_light(portraits, colours, eyes, hair)


def make_face(head, work, motion, portraits, tied, models, out, checkpoint=lambda: None, skin=None, wrinkle_colour=False):
    """Build the new face, put it into the animated character and finish it.

    skin: the portraits with their light, pictures of their surface normals and hair masks, for folds and pores in the skin; or None.
    wrinkle_colour: darken the wrinkles as they deepen; some programs then play no animation at all.
    The clip starts with the motion video: over the last frames before it (the bridge from the rest pose) the face leads from rest to its first expression.
    """
    head, work = Path(head), Path(work)
    first, build, source = head / "first", work / "build", head / "bent_hair.glb"
    build.mkdir(parents=True, exist_ok=True)
    frames, fps, begin = animation_clock(source)
    motion = fit_time(motion, fps)
    start, n = place_clip(len(motion["expression"]), frames, begin)
    tilt = {}
    if "head" in motion:
        with np.load(head / "bent.npz") as bent:
            face = bent["R"]
        tilt = hold_head(str(source), str(work / "held.glb"), face, motion["head"][:n], start, motion_level(source))
        source = work / "held.glb"
    head_mesh(str(source), str(build))
    pull_to_photo(head / "bent.npz", first, build)
    rows, gaze = np.concatenate([motion["expression"][:n], grin(models)[None]]), motion["gaze"][:n]
    report = {
        "build": build_face(str(source), str(build), str(models), portraits, tied, str(first / "photo_fit.npz"), rows, n, n, lids_of_actor=motion["lids"][:n] if "lids" in motion else None),
        "first_frame": start,
        "clip_frames": n,
        **tilt,
    }
    checkpoint()
    step = lambda k: str(work / f"step{k}.glb")
    export_face(str(source), str(build), str(models), gaze, step(0), start, n, fps)
    add_wrinkles(step(0), str(build), str(models), step(1), start, n, fps, wrinkle_colour)
    checkpoint()
    add_cornea(step(1), str(build), step(2))
    colour_lips(step(2), str(build), step(3))
    colour_lids(step(3), str(build), str(models), step(4))
    colour_teeth(step(4), str(build), str(models), step(5))
    tone_eye_white(step(5), str(build), step(6))
    light_mouth(step(6), str(build), step(7))
    last = step(7)
    if skin:
        from .skin_detail import add_skin_detail

        checkpoint()
        report["skin"] = add_skin_detail(last, str(build), str(first), skin["portraits"], skin["normals"], skin["hair"], step(8))
        last = step(8)
    tidy(last, str(out))
    for k in range(9):
        Path(step(k)).unlink(missing_ok=True)
    (work / "held.glb").unlink(missing_ok=True)
    return report


def finish_glasses(glb, head, glasses, models):
    """Put the glasses that fit_head has taken off back on, as a part of their own"""
    head = Path(head)
    return put_on(str(glb), str(head / "first"), str(head / "bent.npz"), str(head / "worn.glb"), glasses, str(models), str(glb))


def make_hair(glb, head, portraits, crops, hair_masks, ear_masks, models, out, face_portraits=None):
    """Replace the generated hair by a body with the hair of the portraits and fine strands.
    For long hair the crops have the larger pictures under "hair" and the head has the portraits that the cameras belong to; portraits and masks are then the larger ones."""
    head = Path(head)
    step = str(out) + ".part"
    cameras, more = head / "first/photo_fit.npz", {}
    if crops.get("hair"):
        with np.load(cameras) as z:
            fit = dict(z)
        names = [str(n) for n in fit["names"]]
        fit["P"] = larger_cameras(fit["P"], names, face_portraits, portraits, crops)
        cameras = Path(str(out) + ".cameras.npz")
        np.savez(cameras, **fit)
        more = {"length": crops["hair_length"], "zoom": crops["front"][2] / crops["hair"]["front"][2]}
        crops = crops["hair"]
    try:
        report = photo_hair(
            str(glb),
            str(head / "bent.glb"),
            str(head / "bent.npz"),
            str(head / "first"),
            str(cameras),
            str(models),
            portraits,
            crops,
            hair_masks,
            ear_masks,
            step,
            **more,
        )
    except NoHair as why:
        logging.getLogger("MeRiTA").warning("The hair step changes nothing: %s", why)
        shutil.copyfile(glb, out)
        return {"skipped": str(why)}
    fix_surface(step, step)
    tidy(step, str(out))
    Path(step).unlink()
    return report


HEAD_SHARE, HEAD_TOP = 0.185, 0.08  # the crop's side as a share of the figure's height, and the room above the head as a share of the side


def head_crop(view, share=HEAD_SHARE):
    """Square around the head of a standing figure on a plain background: (picture, side) with the corner of the square."""
    figure, top, height, background = standing_figure(view)
    columns = np.flatnonzero(figure[top : top + int(height * 0.1)].any(0))
    middle, side = (columns[0] + columns[-1]) / 2, int(height * share)
    corner = int(middle - side / 2), int(top - side * HEAD_TOP)
    crop = Image.new("RGB", (side, side), tuple(int(c) for c in background))
    crop.paste(Image.fromarray(view), (-corner[0], -corner[1]))
    return np.asarray(crop.resize((1024, 1024), Image.LANCZOS)), (*corner, side)
