"""Hair that is only painted on the garment. A braid can hang before the shoulder on one picture of the character sheet and behind it on the next: the generated surface then has it
once and the texture twice, and where the pictures meet the garment gets dark blots."""

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt, label
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .neck import code, distance
from .portrait_hair import plain_background

smooth = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))


def common(colours, many=3000):
    """The colours that a garment is made of, without the rare ones: those can be stains"""
    x = colours[np.random.default_rng(0).choice(len(colours), min(len(colours), many), replace=False)]
    if len(x) < 100:
        return x
    c = code(x)
    alone = cKDTree(c).query(c, k=max(len(x) // 40, 2), workers=8)[0][:, -1]
    return x[alone < 3 * np.median(alone) + 0.004]


def surely_garment(points, colours, seen, labelled, low, hair, chest, room=0.03):
    """Points taken for hair (`labelled`) that no picture shows clearly (~seen) and that have the colour of the garment on the chest: they are no hair.
    low: where a garment can be. Nearer than `room` to hair that is seen it may be the hidden side of a braid, which the generator paints like the garment"""
    out = low & labelled & ~seen
    chest = common(chest) if len(chest) else chest
    if min(len(hair), len(chest)) < 50 or not out.any():
        return out & False
    hair, chest = code(hair), code(chest)
    x = code(colours[out])
    out[out] = distance(chest, x) < 0.5 * distance(hair, x)
    shown = np.flatnonzero(labelled & seen)
    x = code(colours[shown])
    shown = shown[distance(hair, x) < distance(chest, x)]
    if len(shown) and out.any():
        out[out] = cKDTree(points[shown]).query(points[out], workers=8)[0] > room
    return out


def dark_places(figure, blank, head_hair, hair, garment, least=0):
    """Where a picture of the whole figure has the colour of the hair: (what hangs together with the hair of the head, what does not and is a print or another garment).
    What has fewer than `least` pixels is no print. blank: background; head_hair: the hair of the head in this picture; hair, garment: colours of both (n, 3)"""
    x = code(figure.reshape(-1, 3))
    like = (distance(code(hair), x) < 0.7 * distance(code(garment), x)).reshape(blank.shape) & ~blank
    part, count = label(like | head_hair, np.ones((3, 3)))
    ours = np.zeros(count + 1, bool)
    ours[np.unique(part[head_hair])] = True
    ours[0] = False
    hanging = ours[part]
    return hanging & ~head_hair, like & ~hanging & (np.bincount(part.ravel(), minlength=count + 1)[part] >= least)


def flatness(points, normals, where, radius=0.015, step=0.003):
    """1 where the surface around the points `where` keeps its direction, as a shirt does. On a braid, which is as thick as a finger, it turns: 0.9 and less.
    Averaged over the neighbours in `where`, so that a fold or a rim does not count"""
    even = np.unique(np.round(points / step).astype(int), axis=0, return_index=True)[1]  # evenly spread points
    d, j = cKDTree(points[even]).query(points[where], k=80, distance_upper_bound=radius, workers=8)
    found = np.isfinite(d)
    n = normals[even[np.where(found, j, 0)]]
    found &= (n * normals[where][:, None]).sum(-1) > 0  # not the inner side of the cloth
    flat = np.linalg.norm((n * found[..., None]).sum(1), axis=1) / np.maximum(found.sum(1), 1)
    d, j = cKDTree(points[where]).query(points[where], k=min(60, int(where.sum())), distance_upper_bound=0.012, workers=8)
    found = np.isfinite(d)
    return (flat[np.where(found, j, 0)] * found).sum(1) / np.maximum(found.sum(1), 1)


def hangs_from(points, where, roots, step=0.006):
    """which of the points `where` hang together with `roots` (n, 3) through each other"""
    i = np.flatnonzero(where)
    out = np.zeros(len(points), bool)
    if len(i) and len(roots):
        a, b = cKDTree(points[i]).query_pairs(step, output_type="ndarray").T
        part = connected_components(coo_matrix((np.ones(len(a)), (a, b)), shape=(len(i),) * 2), directed=False)[1]
        out[i] = np.isin(part, part[cKDTree(roots).query(points[i], workers=8)[0] < 2 * step])
    return out


def painted_hair(points, normals, colours, cloth, roots, hair, garment, skin, views, bare=None, room=0.02, flat=0.925):
    """(points of the garment that only carry the colour of the hair, points that clearly have its own colour, points of real hair). cloth: points that can be garment; hair, garment, skin: colours of
    them; roots: points of the hair on the head; views: (pixels of the points in the picture of the whole figure, which points it shows, its prints, pixels per m). A dark place that a picture shows apart from the hair, no
more than `room` away, is a print and stays; so does real hair, which is round and hangs from the head.
    bare: points where the neck can be; only there is a round surface in the colour of skin no hair"""
    stain, clean, real = np.zeros((3, len(points)), bool)
    i = np.flatnonzero(cloth)
    if min(len(i), len(hair), len(garment), len(skin)) < 12:
        return stain, clean, real
    x = code(colours[i])
    to_hair, to_garment, to_skin = (distance(code(a), x) for a in (hair, garment, skin))
    clean[i] = to_garment < 0.5 * to_hair
    own = np.ones(len(i), bool)
    for xy, shown, prints, px in views:
        if prints.any():
            near = distance_transform_edt(~prints) / px < room
            q = np.round(xy[i]).astype(int)
            inside = ((q >= 0) & (q < near.shape[::-1])).all(1)
            q = np.clip(q, 0, np.array(near.shape[::-1]) - 1)
            own &= ~(shown[i] & inside & near[q[:, 1], q[:, 0]])
    like = to_hair < 0.6 * to_garment
    stain[i] = like & (to_hair < 0.7 * to_skin)
    real[i] = like & ((to_hair < 0.7 * to_skin) | (False if bare is None else ~bare[i]))
    if not real.any():
        return stain, clean, real
    real[real] = flatness(points, normals, real) < flat
    real = hangs_from(points, real, roots)
    if real.any():  # a flat place in the middle of a braid
        i_, all_ = np.flatnonzero(stain & ~real), stain | real
        d, j = cKDTree(points[all_]).query(points[i_], k=min(200, int(all_.sum())), distance_upper_bound=0.02, workers=8)
        found = np.isfinite(d)
        ours = real[all_][np.where(found, j, 0)] * found
        way = points[all_][np.where(found, j, 0)] - points[i_][:, None]
        way = (way / np.maximum(np.linalg.norm(way, axis=2), 1e-6)[..., None] * ours[..., None]).sum(1) / np.maximum(ours.sum(1), 1)[:, None]
        real[i_] = (ours.sum(1) > 0.6 * found.sum(1)) & (np.linalg.norm(way, axis=1) < 0.6)  # hair on all sides of it, not only on one
    stain &= ~real
    stain[i] &= own
    own_ = np.zeros(len(points), bool)
    own_[i] = own
    # its soft edge has a colour between both
    soft = np.zeros(len(points), bool)
    soft[i] = own & (to_garment >= 0.5 * to_hair) & ~((to_skin < to_garment) & (to_skin < to_hair))
    soft &= ~real
    if real.any():  # what touches it is its rim
        beside = cKDTree(points[real]).query(points, distance_upper_bound=0.004, workers=8)[0] < 0.003
        stain, soft = stain & ~beside, soft & ~beside
    for _ in range(12):  # as far as it hangs together, up to 10 cm
        if stain.any():
            stain |= soft & (cKDTree(points[stain]).query(points, distance_upper_bound=0.01, workers=8)[0] < 0.008)
    left = np.zeros(len(points), bool)
    left[i] = own & ~clean[i] & ~real[i] & ~stain[i]
    if stain.any() and left.any():  # spots of any other colour in and beside it, but not what goes on from the neck or a hand
        spot = left & ~hangs_from(points, left, points[~cloth])
        stain |= spot & (cKDTree(points[stain]).query(points, distance_upper_bound=0.03, workers=8)[0] < 0.02)
    if real.any():
        stain |= tinted(points, colours, clean, real, hair) & own_
    return stain, clean, real


def going_on(points, colours, base, where, many=48):
    """The colour of the points `where`, as those of `base` around them go on"""
    d, j = cKDTree(points[base]).query(points[where], k=min(many, int(base.sum())), workers=8)
    w = 1 / (d + 0.004) ** 2
    return (colours[base][j] * w[..., None]).sum(1) / w.sum(1)[:, None]


def tinted(points, colours, clean, real, hair, reach=0.045, least=0.035):
    """The garment beside real hair (within `reach`) that has taken something of its colour, against the garment further away"""
    out = np.zeros(len(points), bool)
    beside = cKDTree(points[real]).query(points, distance_upper_bound=reach, workers=8)[0] < reach
    away, where = clean & ~beside, clean & beside
    if away.sum() < 50 or not where.any():
        return out
    base = code(going_on(points, colours, away, where))
    change, way = code(colours[where]) - base, np.median(code(hair), 0) - base
    size = np.linalg.norm(change, axis=1)
    out[where] = (size > least) & ((change * way).sum(1) > 0.6 * size * np.linalg.norm(way, axis=1))
    return out


def cover(points, colours, clean, stain, edge=0.005, fade=0.006):
    """(how much of the new colour every point takes, the colour): the garment around the stain goes on over it and a little past its soft edge"""
    amount, fill = np.zeros(len(points)), colours.copy()
    if not stain.any():
        return amount, fill
    away = cKDTree(points[stain]).query(points, workers=8)[0]
    amount = (clean | stain) * (1 - smooth((away - edge) / fade))
    base = clean & ~stain & (away > edge + fade)
    if base.sum() < 50:
        return amount * 0, fill
    i = np.flatnonzero(amount > 0)
    fill[i] = going_on(points, colours, base, i)
    return amount, fill


def tone_of_the_ends(real, colours, points, wanted, painted, near=0.002, fade=0.004):
    """The generated hair below the portraits keeps its own texture and takes the tone that the portraits show at their lower border (`wanted`):
    (share per point, change of log colour). painted: height above which the hair is painted from the portraits already"""
    real = real & (points[:, 1] <= painted)
    if real.sum() < 50 or len(wanted) < 50:
        return np.zeros(len(points)), np.zeros(3)
    change = np.log(wanted + 0.02).mean(0) - np.log(colours[real] + 0.02).mean(0)
    away = cKDTree(points[real]).query(points, distance_upper_bound=near + fade, workers=8)[0]
    return (1 - smooth((np.minimum(away, 1.0) - near) / fade)) * (points[:, 1] <= painted), change


def on_the_garment(points, normals, colours, cloth, roots, hair, skin, views, chin, middle, ahead, painted):
    """The paint for hair that is only painted on the garment, and for the ends of the real hair: amount and colour per point, share and change of tone per point, how many points
    each. Only for a character whose hair hangs down over the garment in one of the pictures.
    views: name -> (picture of the whole figure, (x, y, side) of the part of it that became the 1024 x 1024 portrait, the portrait, hair in it, its pixels per m,
    project(points) -> its pixels, facing); hair: colours of it; middle: x of the body; ahead: how far to the front every point is; painted: height down to which the hair is painted already"""
    nothing = np.zeros(len(points)), colours, np.zeros(len(points)), np.zeros(3), {"painted": 0, "real": 0}
    cloth = cloth & (np.abs(points[:, 0] - middle) < 0.3)  # not the hands, which hang beside the body
    torso = cloth & (np.abs(points[:, 0] - middle) < 0.16) & (points[:, 1] < chin - 0.10) & (points[:, 1] > chin - 0.40) & (views["front"][-1] > 0.3)
    torso &= ahead > np.median(ahead[cloth])  # a pony tail hangs behind
    garment = common(colours[torso])
    if min(len(hair), len(garment), len(skin)) < 200:
        return nothing
    placed, hangs, ends = [], 0.0, []
    for picture, (x, y, side), portrait, hair_mask, px, project, facing in views.values():
        picture = np.asarray(picture)[..., :3].astype("f4") / 255
        head = np.zeros(picture.shape[:2], bool)
        v, u = np.nonzero(cv2.resize(hair_mask.astype("u1"), (side, side), interpolation=cv2.INTER_AREA))
        inside = (v + y >= 0) & (v + y < head.shape[0]) & (u + x >= 0) & (u + x < head.shape[1])
        head[v[inside] + y, u[inside] + x] = True
        hanging, prints = dark_places(picture, plain_background(picture), head, hair, garment, (0.01 * px * side / 1024) ** 2)  # 1 cm2
        k = side / 1024
        xy = project(points) * k + [x, y]
        level = np.median(xy[np.abs(points[:, 1] - chin + 0.05) < 0.01][:, 1])  # 5 cm below the chin
        hangs = max(hangs, float((hanging | head)[int(np.clip(level, 0, len(head))) :].sum()) / (px * k) ** 2)
        placed.append((xy, facing > 0.2, prints, px * k))
        lowest = distance_transform_edt(np.pad(hair_mask, ((0, 1), (0, 0)), mode="edge"))[:-1] > 0.003 * px
        lowest[: int(len(lowest) * 0.88)] = False
        ends.append(portrait[lowest])
    if hangs < 5e-4:  # 5 cm2
        return nothing
    stain, clean, real = painted_hair(points, normals, colours, cloth, roots, hair, garment, skin, placed, points[:, 1] > chin - 0.10)
    if not real.any():  # no hair lies on the garment, so none can have stained it
        return nothing
    return *cover(points, colours, clean, stain), *tone_of_the_ends(real, colours, points, max(ends, key=len), painted), {"painted": int(stain.sum()), "real": int(real.sum())}
