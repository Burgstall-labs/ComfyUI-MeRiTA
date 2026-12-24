"""The moving head from start to end: fit the face, follow a clip, build and finish the face, grow the hair.

Everything except the face detector runs on the CPU. The steps hand files to each other in two folders:

    head/   first/                 head mesh of the bound character, its GNM fit, the fit to the portraits
            bent.glb, bent.npz     the generated head bent to the portraits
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
from .glb_edit import accessor, load
from .hair_labels import bind_hair
from .head_mesh import head_mesh
from .lid_colour import colour_lids
from .lip_colour import colour_lips
from .mouth_light import light_mouth
from .photo_fit import photo_fit
from .photo_hair import photo_hair
from .surface_fix import fix_surface
from .tidy import tidy
from .tooth_colour import colour_teeth
from .warp_head import warp_head
from .wrinkles import add_wrinkles

FACE_VIEWS = ("front", "right", "left")
OPEN_MOUTH = Path(__file__).with_name(
    "open_mouth.npy"
)  # one GNM expression with an open mouth, relative to rest: it places the teeth of every character
GAZE_FACE_PX = 200  # the gaze is followed only when the face is at least this tall in the clip


class NoFace(RuntimeError):
    pass


def detect(detector, image, what, near=None):
    image = np.ascontiguousarray(image)
    found = detector(image, near) if near is not None else None
    if found is None:  # first picture, or the face moved out of reach
        found = detector(image)
    if found is None:
        raise NoFace(f"No face was found in {what}.")
    return found


def fit_head(glb, folder, portraits, detector, models):
    """Fit the GNM head to the bound character and to its portraits, and bend the generated head to the portraits."""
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
    bind_hair(str(folder / "bent.glb"), str(first), str(folder / "bent_hair.glb"))
    return report


def follow_face(frames, head, detector, models, progress=None, rest=None):
    """Expression and gaze of every clip frame, relative to rest: the picture `rest` of the same person, or the median of the first five frames."""
    head = Path(head)
    found = []
    for i, frame in enumerate(frames):
        found.append(detect(detector, frame, f"frame {i} of the face video", found[-1]["xy"] if found else None))
        if progress:
            progress(i + 1, len(frames))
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
    if height < GAZE_FACE_PX:
        gaze[:] = 0
    else:
        for eye in range(2):
            gaze[:, eye] = (Rn.from_rotvec(np.median(gaze[:5, eye], 0)).inv() * Rn.from_rotvec(gaze[:, eye])).as_rotvec()
        gaze = bridge_blinks(gaze, lid_opening(clip["xy"], expression, head, models))
    motion = {"expression": expression[lead:].astype("f4"), "gaze": gaze[lead:].astype("f4")}
    return motion, {"frames": len(frames), "face_height_px": round(height), "gaze_followed": height >= GAZE_FACE_PX, "rest": "picture" if lead else "first five frames"}


def lid_opening(xy, expression, head, models):
    """How open the lids are in every frame, 1 = as at rest, from the landmarks with the movement of the head taken out."""
    shape, marks = gnm.shape(models), gnm.landmark_indices(models)
    with np.load(head / "first/groups.npz") as z:
        groups = dict(z)
    v = np.load(head / "first/photo_fit.npz")["v"].astype(float)
    rest = v[marks]
    skin = groups["skin_exterior"][marks] & ~groups["eyes"][marks]
    moved = np.linalg.norm(np.einsum("tk,kna->tna", expression, shape.expression_basis[:, marks]), axis=2)
    steady = skin & (np.percentile(moved, 95, axis=0) < 0.0025)
    if steady.sum() < 8:
        return np.ones(len(xy))
    base = np.c_[rest[steady], np.ones(steady.sum())]
    pose = [np.linalg.lstsq(base, frame[steady].astype(float), rcond=None)[0] for frame in xy]
    gap = np.zeros((len(xy), 2))
    for e, name in enumerate(("left_eye", "right_eye")):
        centre = v[groups[name] & groups["irises"]].mean(0)
        near = skin & (np.abs(rest[:, 0] - centre[0]) < 0.006) & (np.abs(rest[:, 1] - centre[1]) < 0.02)
        upper, lower = np.flatnonzero(near & (rest[:, 1] > centre[1])), np.flatnonzero(near & (rest[:, 1] <= centre[1]))
        if len(upper) < 3 or len(lower) < 3:
            return np.ones(len(xy))
        upper, lower = upper[np.argsort(rest[upper, 1])[:3]], lower[np.argsort(-rest[lower, 1])[:3]]
        offset = (rest[upper].mean(0) - rest[lower].mean(0))[[0, 2]]
        for t, m in enumerate(pose):
            size = np.linalg.norm(m[1])
            up = m[1] / size
            gap[t, e] = ((xy[t, upper].mean(0) - xy[t, lower].mean(0)) @ up - offset @ m[[0, 2]] @ up) / size
    return (gap / np.median(gap[:5], 0)).min(1)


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


def animation_frames(glb):
    d, b = load(str(glb))
    return max(len(accessor(d, b, s["input"])) for s in d["animations"][0]["samplers"])


def make_face(head, work, motion, portraits, tied, models, out, checkpoint=lambda: None):
    """Build the new face, put it into the animated character and finish it.

    The clip is the end of the animation: over the last frames before it (the bridge from the rest pose) the face leads from rest to its first expression.
    """
    head, work = Path(head), Path(work)
    first, build, source = head / "first", work / "build", head / "bent_hair.glb"
    build.mkdir(parents=True, exist_ok=True)
    n = len(motion["expression"])
    start = animation_frames(source) - n
    if start < 0:
        raise ValueError(f"The face video has {n} frames but the animation only {start + n}.")
    logging.getLogger("MeRiTA").info(f"The face clip ({n} frames) goes to the end of the animation, from frame {start} on. A clip that belongs elsewhere has to be as long as the motion video.")
    head_mesh(str(source), str(build))
    pull_to_photo(head / "bent.npz", first, build)
    rows = np.concatenate([motion["expression"], np.load(OPEN_MOUTH)[None]])
    report = {
        "build": build_face(str(source), str(build), str(models), portraits, tied, str(first / "photo_fit.npz"), rows, n, n),
        "first_frame": start,
    }
    checkpoint()
    step = lambda k: str(work / f"step{k}.glb")
    export_face(str(source), str(build), str(models), motion["gaze"], step(0), start, n)
    add_wrinkles(step(0), str(build), str(models), step(1), start, n)
    checkpoint()
    add_cornea(step(1), str(build), step(2))
    colour_lips(step(2), str(build), step(3))
    colour_lids(step(3), str(build), str(models), step(4))
    colour_teeth(step(4), str(build), str(models), step(5))
    tone_eye_white(step(5), str(build), step(6))
    light_mouth(step(6), str(build), step(7))
    tidy(step(7), str(out))
    for k in range(8):
        Path(step(k)).unlink()
    return report


def make_hair(glb, head, portraits, crops, hair_masks, ear_masks, models, out):
    """Replace the generated hair by a body with the photographed hair and fine strands."""
    head = Path(head)
    step = str(out) + ".part"
    report = photo_hair(
        str(glb),
        str(head / "bent.glb"),
        str(head / "bent.npz"),
        str(head / "first"),
        str(head / "first/photo_fit.npz"),
        str(models),
        portraits,
        crops,
        hair_masks,
        ear_masks,
        step,
    )
    fix_surface(step, step)
    tidy(step, str(out))
    Path(step).unlink()
    return report


HEAD_SHARE, HEAD_TOP = 0.185, 0.08  # the crop's side as a share of the figure's height, and the room above the head as a share of the side


def head_crop(view):
    """Square around the head of a standing figure on a plain background: (picture, side) with the corner of the square."""
    a = view.astype(float)
    background = np.median(a[:8].reshape(-1, 3), axis=0)
    figure = np.abs(a - background).sum(2) > 60
    rows = np.flatnonzero(figure.mean(1) > 0.004)
    if len(rows) < 50:
        raise ValueError("No standing figure on a plain background was found in a view of the character sheet.")
    top, height = rows[0], rows[-1] - rows[0]
    columns = np.flatnonzero(figure[top : top + int(height * 0.1)].any(0))
    middle, side = (columns[0] + columns[-1]) / 2, int(height * HEAD_SHARE)
    corner = int(middle - side / 2), int(top - side * HEAD_TOP)
    crop = Image.new("RGB", (side, side), tuple(int(c) for c in background))
    crop.paste(Image.fromarray(view), (-corner[0], -corner[1]))
    return np.asarray(crop.resize((1024, 1024), Image.LANCZOS)), (*corner, side)
