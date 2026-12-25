"""Puts the photographed ear on the ear of the generated head. The two are not in exactly the same place, so the photograph is stretched from one outline to the other."""

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

NEAR, FAR = 10.0, 18.0  # mm outside the outline: up to NEAR the skin takes the photograph fully, at FAR not any more
NARROW, DEEP = 5.0, 1.5  # mm: pits up to this width and deeper than this are closed
LARGE = 30.0  # mm2: from here on it is the ear canal, which stays open
CLIMB = 3.0  # mm: a cell of the floor of an opening that rises more goes up a curl of hair before the ear
SLOPE = 2.0  # how steeply thick hair comes down to an ear
LIGHT = np.array([0.3, 0.59, 0.11])
sm = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))


def stretch(model, photo):
    """(N, 2) outlines with matching points -> function that says for pixels on the model where to look in the photograph; outside: mm outside the outline"""
    centre = model.mean(0)
    flat = lambda q: np.c_[q - centre, np.ones(len(q))]
    affine = np.linalg.lstsq(flat(model), photo, rcond=None)[0]
    rest = photo - flat(model) @ affine
    tree = cKDTree(model)
    size = np.linalg.norm(np.ptp(model, axis=0))

    def look(q, outside):
        d, j = tree.query(q, k=min(24, len(model)), workers=8)
        w = 1 / (d + 0.01 * size) ** 2
        there = flat(q) @ affine + (rest[j] * w[..., None]).sum(1) / w.sum(1)[:, None]
        return q + (there - q) * (1 - sm(np.maximum(outside, 0) / FAR))[:, None]

    return look


def whole(outline, px, least=40.0):
    """Whether an outline (N, 2) in pixels is that of a whole ear. Where hair covers a part of it, the outline ends at the hair: there is no top, no step in depth, and curls stand out as far"""
    return bool(np.ptp(outline[:, 1]) > least * px)


def ends(outline):
    """(N, 2) outline of an ear in pixels -> which points are the tip of the lobe, and which the top"""
    y = outline[:, 1]
    return y > y.max() - 0.12 * np.ptp(y), y < y.min() + 0.12 * np.ptp(y)


def fits(step, ends_, weight=1.0, extra=0.6):
    """How well an outline lies on the ear of the mesh. step: how far the mesh drops there from the inside to the outside; weight: how much each point counts.
    The top and the lobe count extra: a lobe that hangs 8 mm too low cost nearly nothing"""
    return np.average(step, weights=np.broadcast_to(weight, step.shape)) + extra * sum(step[k].mean() for k in ends_) / 2


def ends_with_the_ear(outline, height, px, reach=1.5, most=5.0):
    """The lower part of an outline (N, 2) that goes on over the neck, below the lobe of the mesh, moves up to that lobe: two lobes, one of them flat on the neck, look like a second ear.
    An outline whose tip lies on the ear, or up to `most` mm beside it, stays as it is. height: mm towards the viewer, px: pixels per mm"""
    size = int(round(40 * px)) | 1  # no part of an ear is that wide
    inside = np.zeros(height.shape, "u1")
    cv2.fillPoly(inside, [np.round(outline).astype(np.int32)], 1)
    over = height - cv2.morphologyEx(height.astype("f4"), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))
    q = np.clip(np.round(outline).astype(int), 0, np.array(height.shape)[::-1] - 1)

    def beside(limit):  # how far each point is from the largest part that stands out more than that, and where that part is; a sloping cheek or neck stands out a few mm as well
        parts = cv2.connectedComponents(((over > max(1.2, limit)) & (inside > 0)).astype("u1"))[1]
        if not parts.any():
            return None
        off, nearest = distance_transform_edt(parts != 1 + np.bincount(parts[parts > 0])[1:].argmax(), return_indices=True)
        return off[q[:, 1], q[:, 0]] / px, nearest[::-1, q[:, 1], q[:, 0]].T

    found = beside(0.6 * np.median(over[inside > 0]))
    if found is None or found[0][ends(outline)[0]].max() <= most:
        return outline
    off, nearest = beside(0.6 * np.percentile(over[inside > 0], 90))
    y = outline[:, 1]
    away = (y > y.max() - 0.4 * np.ptp(y)) & (off > reach)
    move = np.where(away[:, None], nearest - outline, 0.0)
    return outline + np.stack([np.convolve(np.r_[m[-3:], m, m[:3]], np.ones(7) / 7, "valid") for m in move.T], 1)


def apart(scores, places, most=12):
    """The best places to start a search from that lie at least 1 apart from each other; the best ones alone are often one place twelve times"""
    out = []
    for k in np.argsort(-scores):
        if all(np.abs(places[k] - places[i]).max() >= 1.0 for i in out):
            out.append(k)
        if len(out) == most:
            break
    return out


def mirrored(right, left, most=10.0):
    """The ears of a head sit in the same place on both sides, also when the mesh has them further back than the portraits. right, left: how far (mm) each photographed ear moved to
    the ear of the mesh (first across, then down) and, last, how well it lies there. -> the side that went astray and where to look for it, or None"""
    if abs(right[0] + left[0]) <= most:
        return None
    side, good = ("right", left) if right[-1] < left[-1] else ("left", right)
    return side, (-good[0], good[1])


def share(outside, facing, shows):
    """How much of the photograph a place takes. outside: mm outside the outline of the ear; facing: 1 towards the camera, 0 sideways; shows: whether the camera sees it"""
    return (1 - sm((outside - NEAR) / (FAR - NEAR))) * sm((facing - 0.05) / 0.3) * shows


def gain(photo, old, weight):
    """One factor per colour that takes the generated ear to the tone of the photographed one, for the parts that the camera does not see"""
    k = weight > 0.7
    return np.clip(np.median(photo[k], 0) / np.maximum(np.median(old[k], 0), 0.02), 0.7, 1.3) if k.sum() > 50 else np.ones(3)


def settle(points, photo, skin, cheek=None):
    """The photograph is lit differently from the finished skin of face and neck. points: finished skin around the ear, photo, skin: its colour there and here
    cheek: the same two colours all over this side of the face. The hue comes from there: right beside the ear a generated beard or hair can wash out the skin
    Outside its outline (mm) the ear, which is redder, gives way to the very colours of the skin around it, so that the end of the photograph does not show
    -> function that gives the factor for every place; it changes slowly from one side of the ear to the other"""
    if len(points) < 100:
        return lambda p, outside=0.0: np.ones((len(p), 3))
    change = lambda photo, skin: np.log((skin + 0.02) / (photo + 0.02))
    here, tree = change(photo, skin), cKDTree(points)
    ratio, clean = here, np.ones(len(points))
    if cheek is not None and len(cheek[0]) >= 100:
        hue = np.median(change(*cheek) - change(cheek[0] @ LIGHT, cheek[1] @ LIGHT)[:, None], 0)
        # the brightness of what comes out is that of the skin here
        chroma = lambda x: np.log(x + 0.02) - np.log(x + 0.02).mean(1, keepdims=True)
        clean = 1 - sm((np.linalg.norm(chroma(skin) - np.median(chroma(cheek[1]), 0), axis=1) - 0.12) / 0.12)
        ratio = hue + np.log((skin @ LIGHT + 0.02) / ((photo * np.exp(hue)) @ LIGHT + 0.02))[:, None]

    def tone(p, outside=0.0):
        d, j = tree.query(p, k=min(150, len(points)), workers=8)
        w = 1 / (d + 0.004) ** 2
        skin_ = w * clean[j]
        around = (sm(np.broadcast_to(outside, len(p)) / NEAR) * sm(skin_.sum(1) / w.sum(1) / 0.3))[:, None]
        mean = lambda x, w: (x[j] * w[..., None]).sum(1) / np.maximum(w.sum(1), 1e-9)[:, None]
        return np.exp(np.clip(mean(ratio, w) * (1 - around) + mean(here, skin_) * around, -0.5, 0.35))

    return tone


def without_glare(points, colour, outside, skin, skin_colour, in_ear=0.0):
    """The lamp glints on the skin right before the ear. In the tone of the finished skin around it that would be a pale, greenish patch: there it takes the colour of that skin, a tenth lighter: the cheekbone before the ear faces the lamp.
    The same for skin that got a piece of the photographed ear, where the ear of the mesh lies further back.
    outside: mm outside the outline of the ear; further off than a few millimetres it may be a white beard. skin, skin_colour: points of the finished skin; in_ear: 0..1, the
    photograph shows the ear here"""
    if len(skin) < 100:
        return colour
    d, j = cKDTree(skin).query(points, k=min(40, len(skin)), workers=8)
    w = 1 / (d + 0.004) ** 2
    base = (skin_colour[j] * w[..., None]).sum(1) / w.sum(1)[:, None]
    glare = sm(((colour @ LIGHT) / np.maximum(base @ LIGHT, 0.02) - 1.05) / 0.2) * sm(outside / 3.0) * (1 - sm((outside - 11.0) / 4.0))
    glare = np.maximum(glare, in_ear * sm((outside - 1.0) / 2.0))
    return colour * (1 - glare[:, None]) + np.minimum(1.1 * base, 1) * glare[:, None]


def beside(points, old, seen, colour, before=None):
    """The parts that the camera does not see: the colour of the photographed skin next to them with the old light and shade. seen, colour: points that carry the photograph;
    before: their old colours. The generator may have painted hair on the ear: the shade is what is darker than the old colour next to it, and never as dark as hair"""
    d, j = cKDTree(seen).query(points, k=min(12, len(seen)), workers=8)
    w = 1 / (d + 1e-3) ** 2
    near = (colour[j] * w[..., None]).sum(1) / w.sum(1)[:, None]
    usual = near if before is None else (before[j] * w[..., None]).sum(1) / w.sum(1)[:, None]
    light = old.mean(1) / np.maximum(usual.mean(1), 0.02)
    return near * np.clip(light, 0.5 if before is None else 0.75, 1.05)[:, None]


def unseen(points, old, outside, ear, skin):
    """The colours of what the camera does not see: on the ear those of the ear, beside it those of the finished skin there. ear, skin: (points, colours), for the ear also the old colours;
    outside: mm outside the outline of the ear"""
    colour = beside(points, old, *ear)
    if len(skin[0]) < 100:
        return colour
    share_ = sm(outside / NEAR)[:, None]
    return colour * (1 - share_) + beside(points, old, *skin) * share_


def join(face, outside):
    """How much of the paint a place takes next to the new face, whose colours the skin there already continues. face: mm to it; outside: mm outside the outline of the ear"""
    return np.maximum(sm((face - 2.0) / 7.0), 1 - sm(outside / 4.0))


def pressed(above, outside):
    """How far down (mm) hair goes that stands `above` over an ear, `outside` its outline: all the way next to it. Thick hair slopes down to it, a wall would show as smeared streaks"""
    t = np.clip((outside - 4) / 4, 0, 1)
    above = np.maximum(above, 0)
    return np.maximum(above * (1 - t * t * (3 - 2 * t)), above - SLOPE * np.maximum(outside - 4, 0))


def clear_of_hair(mm):
    """How far a place in the photograph can be trusted to show the ear. mm: to the nearest hair in it"""
    return sm((mm - 0.3) / 1.0)


def floor(height, outside, px, mm):
    """Closes small openings and deep narrow pits of the generated ear, which would show the inside of the head or a black hole, with a skin that carries on the height of their edge.
    height: picture of the ear seen from the side, bigger is closer, -9 where there is nothing; outside: mm outside its outline; px: pixels per mm; mm: per unit of height
    -> (N, 2) pixels, (N,) heights, (M, 4) corners"""
    height = height.astype("f8")
    size = 2 * int(round(NARROW / 2 * px)) + 1
    level = cv2.morphologyEx(height.astype("f4"), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))
    inside = outside < -1.5
    open_ = inside & ((height < -8) | (height < level - DEEP / mm))
    _, piece, about, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(open_.astype("u1"), cv2.MORPH_OPEN, np.ones((2, 2), "u1")))
    small = about[:, cv2.CC_STAT_AREA] < LARGE * px**2
    small[0] = False
    open_ = small[piece]
    step = max(int(round(0.5 * px)), 1)
    around = np.ones((2 * step + 1,) * 2, "u1")
    if not open_.any():
        return np.zeros((0, 2)), np.zeros(0), np.zeros((0, 4), int)
    skin = cv2.erode(np.where((height > -8) & ~open_, height, 9.0).astype("f4"), around)  # the rim goes under the skin around the opening
    level = np.where(open_, across(height, open_) - 0.2 / mm, np.where(skin < 8, skin - 0.4 / mm, -9))
    wide = (cv2.dilate(cv2.dilate(open_.astype("u1"), around), around) > 0) & (level > -8)
    rows, columns = np.arange(0, height.shape[0], step), np.arange(0, height.shape[1], step)
    corner = wide[np.ix_(rows, columns)]
    cell = np.argwhere(corner[:-1, :-1] & corner[1:, :-1] & corner[1:, 1:] & corner[:-1, 1:])
    quads = np.stack([(cell[:, 0] + a) * len(columns) + cell[:, 1] + b for a, b in ((0, 0), (1, 0), (1, 1), (0, 1))], 1)
    quads = quads[np.ptp(level[np.ix_(rows, columns)].ravel()[quads], axis=1) * mm <= CLIMB]
    used, quads = np.unique(quads, return_inverse=True)
    y, x = rows[used // len(columns)], columns[used % len(columns)]
    return np.stack((x, y), 1).astype("f8"), level[y, x], quads.reshape(-1, 4)


def facing_like(points, towards, ear, ear_normals):
    """Normals for the closed openings: they are shaded like the ear around them and not like a plate that faces the camera. towards: where that camera is"""
    if not len(points) or not len(ear):
        return towards
    near = ear_normals[cKDTree(ear).query(points, k=min(24, len(ear)), workers=8)[1]]
    n = (near * np.maximum((near * towards[:, None]).sum(-1), 0)[..., None]).sum(1) + 0.1 * towards
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)


def across(height, open_):
    """The height of the surface around, carried smoothly across the open places"""
    number = np.full(open_.shape, -1)
    number[open_] = np.arange(open_.sum())
    y, x = np.nonzero(open_)
    n = len(y)
    degree, right, rows, columns = np.zeros(n), np.zeros(n), [], []
    for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        v, u = np.clip(y + dy, 0, open_.shape[0] - 1), np.clip(x + dx, 0, open_.shape[1] - 1)
        k = number[v, u]
        skin = (k < 0) & (height[v, u] > -8)
        degree += skin | (k >= 0)
        right += np.where(skin, height[v, u], 0)
        rows.append(np.flatnonzero(k >= 0))
        columns.append(k[k >= 0])
    rows, columns = np.concatenate(rows), np.concatenate(columns)
    matrix = coo_matrix((np.r_[degree + 1e-9, -np.ones(len(rows))], (np.r_[np.arange(n), rows], np.r_[np.arange(n), columns])), shape=(n, n)).tocsc()
    out = height.copy()
    out[open_] = spsolve(matrix, right)
    return out


def behind(photo, outside, hair, dark, tone=1.0):
    """What is seen through an opening of the generated ear: the photograph of that place in the tone of the painted ear around it. The ear canal is dark in it as well.
    outside, hair: mm to the outline of the ear and to the nearest hair; dark: for places in the ear that the photograph hides behind hair"""
    hidden = (sm(-outside / 2.0) * (1 - clear_of_hair(hair)))[:, None]
    return photo * tone * (1 - hidden) + dark * hidden


def like_around(points, colours, centre, within=0.006):
    """Number of the point whose colour is the most usual one around a small hole. The corners of the hole itself often lie at the end of the paint"""
    near = np.flatnonzero(np.linalg.norm(points - centre, axis=1) < within)
    if not len(near):
        return int(np.linalg.norm(points - centre, axis=1).argmin())
    return int(near[np.linalg.norm(colours[near] - np.median(colours[near], 0), axis=1).argmin()])


def known(outside, ear):
    """How surely a place belongs to the ear (1) or to the skin next to it, which keeps its own colours further off (0)"""
    return np.maximum(ear, 1 - sm((outside - NEAR) / (FAR - NEAR)))
