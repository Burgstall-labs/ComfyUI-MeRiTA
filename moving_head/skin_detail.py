"""Wrinkles, folds and pores for the skin of the moving face, as a normal map, and its gloss.

Folds come from surface normals that an image model has drawn of the portraits, pores and gloss from the portraits themselves. Only what is finer than
WIDE is taken, so the face keeps the form and the movements of its mesh."""

import cv2
import numpy as np
from PIL import Image
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

from . import say
from .glb_edit import Writer, accessor, image, load
from .raster import out_of_sight, raster
from .skin_light import GREY, camera

WIDE = 0.012  # m
FOLDS = 0.8  # the drawn folds are deeper than those of the portraits
STEEPEST = 25  # degrees that a fold can turn the light at most; shallow folds stay nearly as they are
PORE = 2.5  # degrees that the pores turn the light on half of the skin, on everybody
GLOSS_FADE = 0.035  # m from the edge of the face to its full gloss: a shorter way would end every highlight with a line
SIDES = 0.03  # what a side portrait counts where the front portrait sees the skin well


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def step(low, high, x):
    t = np.clip((x - low) / (high - low), 0, 1)
    return t * t * (3 - 2 * t)


def vertex_normals(points, faces):
    c = np.cross(points[faces[:, 1]] - points[faces[:, 0]], points[faces[:, 2]] - points[faces[:, 0]])
    return unit(np.stack([np.bincount(faces.ravel(), np.repeat(c[:, k], 3), len(points)) for k in range(3)], 1))


def smoother(points, faces, width):
    """-> function that takes the mean of values over the surface, weighted about like a Gaussian of this width: two implicit steps of the heat equation"""
    n = len(points)
    corner = points[faces]
    area = np.linalg.norm(np.cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0]), axis=1)
    joined = csr_matrix((n, n))
    for k in range(3):
        a, b, top = ((k + 1) % 3, (k + 2) % 3, k)
        weight = ((corner[:, a] - corner[:, top]) * (corner[:, b] - corner[:, top])).sum(1) / np.maximum(area, 1e-12)
        joined = joined + csr_matrix((np.clip(weight, 0.02, 5) / 2, (faces[:, a], faces[:, b])), (n, n))
    joined = joined + joined.T
    mass = np.maximum(np.bincount(faces.ravel(), np.repeat(area / 6, 3), n), 1e-14)
    matrix = diags(mass) + width**2 / 4 * (diags(np.asarray(joined.sum(1)).ravel()) - joined)
    solver = splu(matrix.tocsc(), permc_spec="MMD_AT_PLUS_A", options={"SymmetricMode": True})

    def smooth(values):
        for _ in range(2):
            values = np.stack([solver.solve(mass * v) for v in values.T], 1)
        return values

    return smooth


def turn(a, b, x):
    """x, turned the way that takes the direction a to b"""
    v = np.cross(a, b)
    return x + np.cross(v, x) + np.cross(v, np.cross(v, x)) / (1 + np.maximum((a * b).sum(1, keepdims=True), -0.9))


def look_up(picture, at):
    rows = -(-len(at) // 8192)  # cv2.remap needs short rows
    grid = np.zeros((rows * 8192, 2), "f4")
    grid[: len(at)] = at
    grid = grid.reshape(rows, 8192, 2)
    found = cv2.remap(picture, grid[..., 0], grid[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return found.reshape(rows * 8192, -1)[: len(at)]


def blur(x, width):
    if width < 12:
        return cv2.GaussianBlur(x, (0, 0), width)
    small = cv2.GaussianBlur(cv2.resize(x, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA), (0, 0), width / 4)
    return cv2.resize(small, x.shape[1::-1], interpolation=cv2.INTER_LINEAR)


class Texels:
    """The texels that the face uses, and values of its corners there"""

    def __init__(self, uv, triangles, size):
        face, share = raster(uv[triangles] * size - 0.5, np.zeros((len(triangles), 3)), size, size)
        self.size, self.used = size, face >= 0
        self.on = np.flatnonzero(self.used)
        self.face = face.ravel()[self.on]
        self.corners, self.share = triangles[self.face], share.reshape(-1, 3)[self.on]

    def mix(self, values):
        return sum(values[self.corners[:, k]] * self.share[:, k].reshape(-1, *[1] * (values.ndim - 1)) for k in range(3))

    def picture(self, values, empty=0.0):
        out = np.full((self.size**2, *values.shape[1:]), empty, "f4")
        out[self.on] = values
        return out.reshape(self.size, self.size, *values.shape[1:])

    def to_corners(self, values, n, index):
        """mean of the texels around each point; index: corner -> point"""
        at = index[self.corners]
        total = sum(np.stack([np.bincount(at[:, k], self.share[:, k] * v, n) for v in values.T], 1) for k in range(3))
        return total / np.maximum(sum(np.bincount(at[:, k], self.share[:, k], n) for k in range(3)), 1e-9)[:, None]


def _tangents(points, normals, uv, triangles):
    e1, e2 = points[triangles[:, 1]] - points[triangles[:, 0]], points[triangles[:, 2]] - points[triangles[:, 0]]
    u1, u2 = uv[triangles[:, 1]] - uv[triangles[:, 0]], uv[triangles[:, 2]] - uv[triangles[:, 0]]
    sign = np.sign(u1[:, 0] * u2[:, 1] - u2[:, 0] * u1[:, 1])[:, None]
    along, down = unit((e1 * u2[:, 1:] - e2 * u1[:, 1:]) * sign), unit((e2 * u1[:, :1] - e1 * u2[:, :1]) * sign)
    x, up = np.zeros_like(points), np.zeros_like(points)
    for k in range(3):
        np.add.at(x, triangles[:, k], along)
        np.add.at(up, triangles[:, k], -down)
    x = unit(x - (x * normals).sum(1, keepdims=True) * normals)
    hand = np.sign((np.cross(normals, x) * up).sum(1))
    return x, np.where(hand == 0, 1, hand)


def add_skin_detail(glb, build, first, portraits, normals, hair, out):
    """glb: character with the new face; build: its work folder (face.npz, groups.npz); first: folder with photo_fit.npz.
    portraits: as they were before the light was taken out; normals: pictures of their surface normals (red right, green up, blue to the camera), any size;
    hair: masks. All by view name."""
    d, b = load(glb)
    mesh = next(m for m in d["meshes"] if m.get("name") == "gnm_face")
    part = next(p for p in mesh["primitives"] if d["materials"][p["material"]].get("name") == "gnm_face")
    material = d["materials"][part["material"]]
    P, N, UV = (accessor(d, b, part["attributes"][k]).astype("f8") for k in ("POSITION", "NORMAL", "TEXCOORD_0"))
    T = accessor(d, b, part["indices"]).reshape(-1, 3).astype(int)
    base = material["pbrMetallicRoughness"]
    colour = np.asarray(image(d, b, d["textures"][base["baseColorTexture"]["index"]]["source"]).convert("RGB")).astype("f4") / 255
    face, groups, fit = (dict(np.load(f)) for f in (f"{build}/face.npz", f"{build}/groups.npz", f"{first}/photo_fit.npz"))
    rest, fitted = face["gw"].astype("f8"), fit["v"].astype("f8")

    # corners at the same place are one point
    points, index = np.unique(np.round(P, 6), axis=0, return_inverse=True)
    index = index.ravel()
    F = index[T]
    F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 2] != F[:, 0])]
    smooth, texels = smoother(points, F, WIDE), Texels(UV, T, len(colour))
    own_corner = vertex_normals(points, F)
    place, shading, own = texels.mix(P), unit(texels.mix(N)), unit(texels.mix(own_corner[index]))

    # the same texels on the face that was fitted to the portraits, and how that one lies to this one
    there = Texels(np.asarray(face["tu"]).reshape(-1, 2), np.arange(len(face["tu"]) * 3).reshape(-1, 3), len(colour))
    where = np.full(len(colour) ** 2, -1)
    where[there.on] = np.arange(len(there.on))
    where = where[texels.on]
    known = where >= 0
    corner_of = face["Fp"].reshape(-1)
    at = there.mix(fitted[corner_of])[where]
    toward = unit(there.mix(vertex_normals(fitted, face["F"])[corner_of]))[where]
    same = groups["skin_exterior"] & groups["hockey_mask"]
    u, _, v = np.linalg.svd((rest[same] - rest[same].mean(0)).T @ (fitted[same] - fitted[same].mean(0)))
    to_character = u @ np.diag([1, 1, np.linalg.det(u @ v)]) @ v
    surface = face["F"][(groups["skin_exterior"] & ~groups["mouth_sock"])[face["F"]].all(1)]

    def wide(directions, weight):
        """their wide form where they are seen"""
        return unit(texels.mix(unit(smooth(texels.to_corners(directions * weight[:, None], len(points), index)) + 1e-9 * own_corner)[index]))

    total, weights, light, ahead = np.zeros_like(place), np.zeros(len(place)), np.zeros((len(place), 3)), 0
    for k, name in enumerate(map(str, fit["names"])):
        pixels, depth = camera(fit, k, at)
        all_pixels, all_depth = camera(fit, k, fitted)
        R = cv2.Rodrigues(fit["P"][k][:3].astype("f8"))[0]
        size = len(portraits[name])
        zoom = len(normals[name]) / size
        drawn = unit(look_up(normals[name].astype("f4") / 127.5 - 1, (pixels + 0.5) * zoom - 0.5).astype("f8"))
        covered = cv2.GaussianBlur(cv2.dilate(hair[name].astype("f4"), np.ones((9, 9))), (0, 0), 3)
        covered = look_up(covered, pixels)[:, 0]
        weight = step(0.25, 0.85, (toward @ R.T)[:, 2]) ** 2 * (1 - step(0.1, 0.5, covered)) * known
        weight = weight * ~out_of_sight(pixels, depth, all_pixels, all_depth, surface, 0.004, size)
        if name == "front":
            ahead = step(0, 0.5, weight)
        else:
            weight = weight * (1 - (1 - SIDES) * ahead)
        # the pictures do not agree on the wide form: each gives only what is finer, else there would be a step where one takes over from the other
        drawn = unit(drawn @ R @ to_character.T)
        total += weight[:, None] * unit(turn(wide(drawn, weight), wide(own, weight), drawn))
        light += weight[:, None] * look_up(portraits[name].astype("f4") / 255, pixels)
        weights += weight
    seen = step(0, 0.25, weights)
    wanted = unit(unit(total + 1e-9 * own) * seen[:, None] + own * (1 - seen[:, None]))

    # not on the eyes, in the mouth and where the face joins the head
    def away(group):
        return cKDTree(rest[group]).query(place, workers=-1)[0]

    skin = groups["skin_exterior"]
    eye, sock, lip = away(groups["eye_sockets"] | groups["eyes"]), away(groups["mouth_sock"]), away((groups["upper_lip"] | groups["lower_lip"]) & skin)
    near, which = cKDTree(rest).query(place, k=6, workers=-1)
    near = 1 / (near + 3e-4)
    edge = (face["bdg"][which] * near).sum(1) / near.sum(1)
    use = (seen > 0.5) * step(0.0008, 0.004, eye) * step(0.001, 0.005, sock) * step(0.004, 0.018, edge)
    filled, on = texels.used.astype("f4"), texels.picture(use)
    narrow = cv2.erode(np.where(texels.used, on, 1).astype("f4"), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)))
    use = np.minimum(on, blur(narrow * filled, 8) / np.maximum(blur(filled, 8), 1e-4)).ravel()[texels.on]
    straight = (wanted * shading).sum(1)
    angle = np.arccos(np.clip(straight, -1, 1)) * FOLDS * use
    angle = np.radians(STEEPEST) * np.tanh(angle / np.radians(STEEPEST))
    new = np.cos(angle)[:, None] * shading + np.sin(angle)[:, None] * unit(wanted - straight[:, None] * shading)

    # as a normal map. Renderers mix the frames of the corners without making them unit length again
    tangent, hand = _tangents(P, N, UV, T)
    frame = np.stack((texels.mix(tangent), texels.mix(np.cross(N, tangent) * hand[:, None]), texels.mix(N)), 2)
    folds = texels.picture(unit(np.linalg.solve(frame + 1e-9 * np.eye(3), new[..., None])[..., 0]))

    # pores: the finest marks of the portraits as height. Hair lies on the skin and does not dent it
    across = texels.picture(place)
    mm = np.ones(filled.shape, "f4")
    dx = np.linalg.norm(across[1:-1, 2:] - across[1:-1, :-2], axis=2) * 500
    dy = np.linalg.norm(across[2:, 1:-1] - across[:-2, 1:-1], axis=2) * 500
    inner = cv2.erode(filled, np.ones((3, 3)))[1:-1, 1:-1] > 0
    mm[1:-1, 1:-1][inner] = np.sqrt(np.clip(dx * dy, 1e-4, 4))[inner]
    core = texels.picture(step(0, 0.012, edge))
    middle = texels.picture(step(0, 0.012, edge) * seen) > 0.9
    if middle.sum() < 1000:
        raise ValueError("The portraits show hardly any skin of the face.")
    report = {"seen": round(float((seen > 0.5).mean()), 3), "folds_degrees": np.percentile(np.degrees(angle[use > 0.5]), (50, 90, 99)).round(1).tolist()}
    pixels_per_mm = 1 / float(np.median(mm[middle]))
    painted = colour.reshape(-1, 3)[texels.on]
    light = painted + seen[:, None] * (light / np.maximum(weights, 1e-6)[:, None] - painted)
    grey = np.log(np.where(texels.used, texels.picture(light) @ GREY, np.median(light @ GREY)).astype("f4") + 0.03)
    plain = np.log(colour @ GREY + 0.03)
    fine = blur(grey, max(0.12 * pixels_per_mm, 0.4)) - blur(grey, 0.9 * pixels_per_mm)

    def slope(height):
        return [cv2.Sobel(height, cv2.CV_32F, *axis, ksize=3) / 8 / np.maximum(mm, 0.05) for axis in ((1, 0), (0, 1))]

    # glints make the marks of dark or oily skin twice as strong in the picture; the pores are not deeper
    even = np.tan(np.radians(PORE)) / max(1.05 * float(np.median(np.hypot(*slope(np.clip(fine, -0.12, 0.12)))[middle])), 1e-6)
    fine = fine * np.float32(np.clip(even, 0.3, 1.6))

    def around(x, width):
        return blur(x * filled, width) / np.maximum(blur(filled, width), 1e-3)

    hairy = step(0.035, 0.085, np.sqrt(np.maximum(around(fine**2, 6 * pixels_per_mm), 0))).astype("f4")
    gx, gy = slope(np.clip(fine, -0.12, 0.12) * (1 - 0.75 * hairy) * 1.05)
    steep = np.hypot(gx, gy)
    gain = 0.45 * np.tanh(steep / 0.45) / np.maximum(steep, 1e-6) * core * texels.picture(step(0.001, 0.004, eye) * step(0.0005, 0.002, sock))
    up = np.maximum(folds[..., 2], 0.2)
    bumps = unit(np.stack((folds[..., 0] / up - gx * gain, folds[..., 1] / up + gy * gain, np.ones_like(up)), 2))
    report["pores_degrees"] = np.percentile(np.degrees(np.arctan(steep[middle])), (50, 90, 99)).round(1).tolist()

    # gloss: smoother where the portrait shone and on the lips; at the edge of the face like the body
    shine = around(grey - plain, 5 * pixels_per_mm)
    glossy = texels.picture(step(0, GLOSS_FADE, edge))
    rough = 0.56 - 0.13 * step(0, 0.25, shine - np.median(shine[middle])) - 0.08 * texels.picture(1 - step(0, 0.0015, lip))
    rough = np.clip(rough + 0.1 * hairy - 0.8 * np.clip(fine, -0.1, 0.1), 0.34, 0.8) * glossy + 0.8 * (1 - glossy)
    # nostrils are hollows: they keep the dark that the picture has there
    nose = texels.picture(1 - step(0.002, 0.006, away(groups["nose_region"] & skin)))
    hollow = around(grey, 0.5 * pixels_per_mm) - np.median(grey[middle])
    hollow = step(0, 1, (0.5 - np.exp(hollow)) / 0.18) * nose * core * texels.picture(step(0.006, 0.01, eye) * step(0.003, 0.006, lip))
    dark = np.minimum(colour, texels.picture(light) * 1.02)
    colour = colour + hollow[..., None] * (dark - colour)

    # past the edge of the pieces the values of the nearest texel
    gap, label = cv2.distanceTransformWithLabels((~texels.used).astype("u1"), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    nearest = np.zeros(label.max() + 1, int)
    nearest[label[texels.used]] = texels.on
    bumps = bumps.reshape(-1, 3)[nearest[label]]
    bumps[gap > 40] = 0, 0, 1

    def picture(x):
        return Image.fromarray((np.clip(x, 0, 1) * 255).round().astype("u1"))

    w = Writer(d, b)
    base["baseColorTexture"] = {**base["baseColorTexture"], "index": w.png(picture(colour))}
    base["metallicRoughnessTexture"] = {"index": w.png(picture(np.stack((np.ones_like(rough), rough, np.zeros_like(rough)), 2)))}
    base.update(roughnessFactor=1.0, metallicFactor=0.0)
    material["normalTexture"] = {"index": w.png(picture(bumps * 0.5 + 0.5))}
    material.setdefault("extensions", {})["KHR_materials_specular"] = {"specularFactor": 0.75}  # skin reflects a little less than plastic
    d["extensionsUsed"] = sorted({*d.get("extensionsUsed", []), "KHR_materials_specular"})
    part["attributes"]["TANGENT"] = w.accessor(np.c_[tangent, hand].astype("f4"), "VEC4", 34962)
    w.save(out)
    say("skin detail", report)
    return report
