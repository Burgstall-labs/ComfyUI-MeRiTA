"""Long hair: how far down it reaches on the character sheet, and the cameras of the larger pictures that hold all of it."""

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt, label
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .neck import code, distance
from .under_hair import border

LONG_HAIR, LONGEST_HAIR = 0.165, 0.45  # shares of the height: hair that reaches further down is not whole in the picture of the head, and how far it is followed
smooth = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))


def standing_figure(view):
    """(mask, first row, height, background colour) of a standing figure on a plain background"""
    a = view.astype(float)
    background = np.median(a[:8].reshape(-1, 3), axis=0)
    figure = np.abs(a - background).sum(2) > 60
    rows = np.flatnonzero(figure.mean(1) > 0.004)
    if len(rows) < 50:
        raise ValueError("No standing figure on a plain background was found in a view of the character sheet.")
    return figure, rows[0], rows[-1] - rows[0], background


def hair_end(view):
    """How far down from the top of the head the surface goes on in the colour of the hair, as a share of the height of the figure"""
    figure, top, height, _ = standing_figure(view)
    c = view.astype(float) / 255
    colour = np.stack((c.sum(2) * 0.2, (c[..., 0] - c[..., 1]) * 1.6, (c[..., 1] - c[..., 2]) * 1.6), -1)
    crown = figure.copy()
    crown[top + int(0.04 * height) :] = False
    crown = cv2.erode(crown.astype("u1"), np.ones((3, 3))) > 0
    if crown.sum() < 50:
        return 0.0
    known = colour[crown]
    known = known[np.random.default_rng(0).permutation(len(known))[:3000]]
    tree = cKDTree(known)
    limit = np.percentile(tree.query(known, k=13)[0][:, -1], 95) * 1.5 + 0.02
    upper = figure.copy()
    upper[top + int(0.6 * height) :] = False
    alike = np.zeros(figure.shape, "u1")
    alike[upper] = tree.query(colour[upper], k=12)[0][:, -1] < limit
    k = max(int(height * 0.006), 1)
    _, part = cv2.connectedComponents(cv2.morphologyEx(alike, cv2.MORPH_OPEN, np.ones((k, k))))
    count = np.bincount(part[crown & (part > 0)], minlength=1)
    if not count.any():
        return 0.0
    rows = np.flatnonzero((part == count.argmax()).sum(1) > 0.02 * height)
    return float((rows[-1] - top) / height) if len(rows) else 0.0


def long_hair(views):
    """How far down the hair reaches (share of the height) when the pictures of the head do not hold it, else None.
    The view from behind decides: there the nape keeps short hair apart from a garment of the same colour."""
    end = {name: hair_end(view) for name, view in views.items()}
    sides = min(end["right"], end["left"])
    if end["back"] < LONG_HAIR or sides < LONG_HAIR:
        return None
    return min(max(end["back"], sides, end["front"] if end["front"] < end["back"] + 0.1 else 0), LONGEST_HAIR)


def to_larger(crop, larger, size=1024):
    """(scale, shift x, shift y): where a pixel of the picture of the head lies in the larger picture that is cut from the same view. crop, larger: (x, y, side)"""
    scale = crop[2] / larger[2]
    return np.array([scale, *((np.array(crop[:2], float) - larger[:2]) * size / larger[2])])


def settle(small, larger, guess, without=None):
    """The two pictures were restored apart from each other: a few pixels between them are measured on what both show, but for the places `without`.
    Returns (scale, shift x, shift y)"""
    size = larger.shape[0]
    grey = lambda x: cv2.GaussianBlur(cv2.cvtColor(x, cv2.COLOR_RGB2GRAY).astype("f4") / 255, (0, 0), 2)
    place = lambda s: np.array([[s[0], 0, s[1]], [0, s[0], s[2]]], "f4")
    shown = cv2.warpAffine(cv2.GaussianBlur(small, (0, 0), 0.5 / guess[0]), place(guess), (size, size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    there = cv2.warpAffine(np.full(small.shape[:2], 255, "u1"), place(guess), (size, size), flags=cv2.INTER_NEAREST)
    there = cv2.erode(there, np.ones((9, 9)))
    if without is not None:
        there[without] = 0
    try:
        # w: place in the larger picture -> place in the shown one
        w = cv2.findTransformECC(grey(larger), grey(shown), np.eye(2, 3, dtype="f4"), cv2.MOTION_AFFINE, (3, 100, 1e-5), there, 5)[1].astype(float)
    except cv2.error:
        return guess
    back = np.linalg.inv(np.r_[w, [[0, 0, 1]]])
    s = np.sqrt(np.linalg.det(back[:2, :2]))
    centre = np.array([guess[0] * size / 2 + guess[1], guess[0] * size / 2 + guess[2]])
    moved = back[:2, :2] @ centre + back[:2, 2]
    if abs(s - 1) > 0.05 or np.abs(moved - centre).max() > 0.04 * size:
        return guess
    return np.array([guess[0] * s, *(moved - guess[0] * s * size / 2)])


def larger_cameras(cameras, names, small, larger, crops):
    """Cameras (rotation 3, log scale, middle x, y) of the pictures of the head -> those of the larger pictures"""
    out = np.array(cameras, "f8")
    for k, name in enumerate(names):
        scale, x, y = settle(small[name], larger[name], to_larger(crops[name], crops["hair"][name]))
        out[k, 3] += np.log(scale)
        out[k, 4:6] = out[k, 4:6] * scale + [x, y]
    return out


def like_hair(hair, cloth, skin):
    """How much points look like hair, from the distances of their colours to those of the hair, the garment and the skin; and how much paint of the hair they would carry
    if they were garment"""
    other = np.minimum(cloth, skin)
    return smooth((other / np.maximum(hair + other, 1e-6) - 0.42) / 0.2), smooth((cloth / np.maximum(hair + cloth, 1e-6) - 0.3) / 0.12)


def alike(points, shown, seen, colour, chin):
    """whether the garment has the colour of the hair: most of what the pictures show without hair below the chin looks like hair"""
    bare = (points[:, 1] < chin) & (seen > 0.5) & (shown < 0.05)
    return bool(bare.sum() > 500 and (colour[bare] > 0.5).mean() > 0.5)


def below_the_chin(points, shown, seen, colour, field, chin, hair):
    """Which points are hair. Above the chin that is known (hair); below it long hair lies on the shoulders, seen from no side, and the generated one ends elsewhere than
    the photographed one: there what the portraits show (shown, by how well they see it) and what has the colour of hair (colour, 0 to 1) count together, evened out over 8 mm.
    Only what hangs together with the hair further up counts: a shadow on the sleeve can have its colour too. A garment in the colour of the hair is known by the pictures alone"""
    sees = np.clip(seen / 0.4, 0, 1)
    if alike(points, shown, seen, colour, chin):
        p = field(shown * sees, 8.0) / np.maximum(field(sees, 8.0), 0.1)
    else:
        p = field(np.maximum(shown * sees, colour), 8.0)
    hair = np.where(points[:, 1] < chin, p > 0.5, hair)
    if hair.any():
        cell = np.round((points - points.min(0)) / 0.004).astype(int) + 1
        grid = np.zeros(cell.max(0) + 2, bool)
        grid[tuple(cell[hair].T)] = True
        part = label(grid, np.ones((3, 3, 3)))[0][tuple(cell.T)]
        above = np.bincount(part[hair & (points[:, 1] > chin)], minlength=part.max() + 1) > 0
        hair = hair & above[part]
    return hair


def falls(height):
    """How much the edge of long hair is the end of a lock (1) and not a hairline (0). height: m above the eyes. Long hair grows at the top of the forehead and falls over the temples;
    there nothing of the skin shows through it"""
    return 1 - smooth((height - 0.030) / 0.020)


def beside_the_face(points, off_skin, to_hair, chin_y):
    """which points are strands of long hair beside the face, whatever their colour: they stand clear of the head, above the chin and next to hair. The generator colours the skin and
    the thin strands before it alike, and an ear that the hair covers in the portraits is a lump under the hair"""
    return (off_skin > 6e-3) & (to_hair < 0.03) & (points[:, 1] > chin_y)


def covers(points, shown, distance, chin):
    """How much hair every point of the new hair body carries by what the pictures show there (shown, 0 to 1). Below the chin the generated hair ends elsewhere than the
    photographed one, and what stuck out from under the new hair had a torn edge of its own: there the new hair covers all of it. distance: of each point from the generated hair"""
    return np.where(points[:, 1] < chin, np.maximum(shown, 1 - smooth((distance - 0.002) / 0.004)), shown)


ENDS = 0.055  # m: how far beyond the hair the garment still carries painted hair
ARMS = [*range(39, 74), *range(75, 110)]  # joints of the skeleton from the shoulder to the fingers
STRANDS = 0.015  # m: how far beyond the hair body single strands may lie on the garment


def deep_inside(mask, scale, deep=12.0, least=3.0):
    """The part of the hair in a picture (scale: pixels per mm) that lies `deep` mm from its edge, where the background shines through; less where it is thin"""
    far = distance_transform_edt(mask) / scale
    return far > max(min(deep, 0.6 * far.max()), least)


def solid(distance):
    """How far a picture shows the colour of hair so many mm from the background, and not the white that shines through the loose strands at the outline"""
    return smooth((distance - 6) / 12)


def shows(hair, cloth, other):
    """hair, cloth, other: samples of what they look like in the pictures. Returns a function: colours -> (how sure they are hair or cloth and not skin or background,
    how much of them is cloth)"""

    def judge(colour):
        x = code(colour)
        h, c, o = (distance(code(s), x) for s in (hair, cloth, other))
        return smooth((o / np.maximum(o + np.minimum(h, c), 1e-6) - 0.45) / 0.15), smooth((h / np.maximum(h + c, 1e-6) - 0.25) / 0.5)

    return judge


def ends(points, hair, garment, stain, old, shown, seen):
    """The generated paint of hair and garment runs together around the ends of long hair; there the pictures show it. hair, garment: which points are which;
    stain: how much paint of the hair a point carries; old, shown: their colours now and in the pictures, seen: how well the pictures show them.
    Returns how much of the picture each point takes and the step from its garment to the one of the character: where the paint is clean again that stays as it is"""
    distance = np.full(len(points), np.inf)
    distance[garment] = cKDTree(points[hair]).query(points[garment], distance_upper_bound=2.5 * ENDS, workers=8)[0]
    found = np.isfinite(distance)
    amount = np.maximum(np.where(found, 1 - smooth((distance - 0.7 * ENDS) / (0.3 * ENDS)), 0) * smooth(seen / 0.4), stain * found) * garment * ~hair
    clean = garment & ~hair & (distance > ENDS) & found & (seen > 0.5) & (stain < 0.1)
    offset = np.median(old[clean] - shown[clean], 0).clip(-0.2, 0.2) if clean.sum() > 200 else np.zeros(3)
    return amount, offset


def gaps(cloth, white, colours):
    """0 to 1: how much a colour is the white that the generator left where it painted nothing, and not one of the garment. cloth, white: samples of both"""
    x = code(colours)
    c, w = distance(code(cloth), x), distance(code(white), x)
    return smooth((c / np.maximum(c + w, 1e-6) - 0.6) / 0.2)


def on_the_neck(neck, hair, below, off_skin, aside=0.0, hair_coloured=False, alike=False):
    """The neck without the hair below the chin that hangs more than 3 cm off the skin, and without the shoulders where they are hair or have its colour: a garment in the colour of the
    hair is not told from it, and it lies as near to the skin as the neck does. aside: m to the side of the middle of the neck; alike: whether the garment has the colour of the hair, then what has it is no neck before the chest either"""
    return neck & ~(hair & below & (off_skin > 0.03)) & ~(below & ((aside > 0.10) | alike) & (hair | hair_coloured))


def loose_strands(picture, hair, scale, skin, wide=8.0, reach=40.0, step=0.07):
    """Thin dark lines beside the hair in a picture: strands that cross the neck and that the mask of the hair leaves out. scale: pixels per mm; skin: colours of the skin in the picture"""
    if not len(skin):
        return np.zeros(hair.shape, bool)
    light = picture.astype("f4") @ np.array([0.3, 0.59, 0.11], "f4")
    side = int(wide * scale) | 1
    around = np.dstack([cv2.morphologyEx(c, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (side, side))) for c in (*cv2.split(picture.astype("f4")), light)])
    colour, around = around[..., :3], around[..., 3]
    share = lambda c: c / np.maximum(c.sum(-1, keepdims=True), 0.05)
    on_skin = np.linalg.norm(share(colour) - np.median(share(np.asarray(skin)), 0), axis=-1) < 0.06
    thin = (around - light > step * around) & on_skin & ~hair & (distance_transform_edt(~hair) < reach * scale)
    return distance_transform_edt(~thin) < 0.5 * scale if thin.any() else thin


def stays(points, hair, below, neck, garment, painted, height, near=0.012):
    """The generated hair that stays visible below the chin; not the thin remains of it that lie on the neck, closer to bare skin than to the garment, and are painted as
    skin (painted: how much, or None)"""
    out = hair & below
    skin = neck & ~hair
    if painted is not None and skin.any():
        k = np.flatnonzero(out & neck & (painted > 0.5) & (height < near))
        far = cKDTree(points[garment]).query(points[k])[0] if garment.any() else np.inf
        out[k[cKDTree(points[skin]).query(points[k])[0] < far]] = False
    return out


def only_hangs(bare, height, lobe):
    """Where long hair hangs before bare skin (bare) and does not grow on it: below the ears (lobe: height of their lower end). There the skin gets no hairline from the pictures"""
    return bare & (height < lobe)


def goes_on(neck, skin, over=0.05, least=100):
    """0 to 1: how much of a new tone the points of the neck take. It ends softly over some centimetres where the bare skin (points of it) goes on beyond the neck, as in a wide collar"""
    if len(skin) < least:
        return np.ones(len(neck))
    return smooth(cKDTree(skin).query(neck, workers=8)[0] / over)


def even_skin(points, colours, neck, painted, skin, garment, least=500, cloth=None):
    """Long hair hides parts of the neck from every picture, and the generator left spots of hair there. (which points may change, colour of the painted neck around them).
    painted: how much a point was painted from the pictures; skin, garment: colours of both; cloth: points of the garment beyond the neck, when they are known: a dark spot that does not
    hang together with them is hair, however much it looks like the garment"""
    much, new = np.zeros(len(points)), colours.copy()
    good, rest = neck & (painted > 0.9), np.flatnonzero(neck & (painted < 0.9))
    if min(good.sum(), len(rest), len(skin), len(garment)) < 1 or good.sum() < least:
        return much, new
    d, j = cKDTree(points[good]).query(points[rest], k=64, workers=8)
    w = 1 / (d + 0.003) ** 2
    new[rest] = (colours[good][j] * w[..., None]).sum(1) / w.sum(1)[:, None]
    look = code(colours[rest])
    worn = distance(code(garment), look) < distance(code(skin), look)
    if cloth is not None and worn.any():
        worn = hangs_on(points[rest], worn, cloth)
    if worn.any():  # and what lies right beside the garment may be its seam
        worn |= cKDTree(points[rest][worn]).query(points[rest], workers=8)[0] < 0.004
    much[rest] = ~worn * smooth((0.03 - d[:, 0]) / 0.015) * (1 - painted[rest])
    return much, new


def hangs_on(points, which, cloth, near=0.004):
    """Those of the marked points that hang together with the points of the cloth over steps of a few millimetres"""
    out = np.zeros(len(points), bool)
    i = np.flatnonzero(which)
    if not len(i) or not len(cloth):
        return out
    pairs = cKDTree(points[i]).query_pairs(near, output_type="ndarray")
    piece = connected_components(coo_matrix((np.ones(len(pairs)), pairs.T), (len(i), len(i))), directed=False)[1]
    touches = np.isin(piece, piece[cKDTree(cloth).query(points[i], workers=8)[0] < near])
    out[i[touches]] = True
    return out


def spots(old, new):
    """0 to 1: how clearly the paint is another one than that of the skin around, and not only a soft shadow"""
    return smooth((np.abs(old - new).max(1) - 0.05) / 0.06)


def closed(share, quads, where, whole=0.7):
    """share of hair at the points of its sheet: a low one is the rim that goes under the skin. In long hair it can also be a place in the middle that lies close to the
    shoulder. There (where) it becomes 1, if the place does not hang together with the edge of the sheet"""
    edge = border(quads, len(share))
    low = (share <= whole) | edge
    e = np.concatenate([quads[:, [k, (k + 1) % 4]] for k in range(4)])
    e = e[low[e].all(1)]
    part = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(share),) * 2), directed=False)[1]
    return np.where(low & where & ~np.isin(part, np.unique(part[edge])), 1.0, share)


def stands_off(points, height, hair, garment):
    """0 to 1: how much a point of the hair stands off the garment (points of it that the pictures see); height: of all points above the same skin. The generated hair often
    ends a few centimetres below the photographed one: where it lies on the garment it can carry the garment that the pictures show there, but the end of a thick mane cannot"""
    out = np.zeros(len(points))
    if hair.any() and garment.sum() >= 200:
        j = np.flatnonzero(garment)[cKDTree(points[garment]).query(points[hair], k=200, workers=8)[1]]
        out[hair] = smooth((height[hair] - np.median(height[j], 1) - 0.012) / 0.01)
    return out


def mean_colour(points, colours, count=64):
    """The colour of the surface around each point, without its strands"""
    return np.exp(np.log(colours + 0.02)[cKDTree(points).query(points, k=count, workers=8)[1]].mean(1)) - 0.02


def strands(fill, old, mean, much):
    """fill with the light and dark strands that the old paint has around its mean, but not with what is far lighter or darker; much: 0 to 1"""
    grey = lambda c: np.log(np.maximum(c, 0) + 0.02).mean(1)
    step = grey(old) - grey(mean)
    return np.clip((fill + 0.02) * np.exp(step * (1 - smooth((np.abs(step) - 0.25) / 0.25)) * much)[:, None] - 0.02, 0, 1)


def unseen(points, hair, hair_colours, clean, colours, arm, off=0):
    """What to paint where no picture shows the garment beside long hair: near the hair its ends, further away the garment next to it. hair, hair_colours: points of
    the hair with their colours in the pictures; clean: which points carry good paint of the garment, colours: of all points; arm: how much they belong to an arm, which
    hangs in the pictures but not on the model, so that hair on that sleeve does not belong on this one; off: 1 for points of the hair itself.
    Returns how much each point belongs to the ends of the hair, and the colour"""
    d, j = cKDTree(hair).query(points, k=16, workers=8)
    near = (1 - smooth((d[:, 0] - STRANDS) / (0.7 * STRANDS))) * (1 - smooth((arm - 0.2) / 0.4))
    near = np.maximum(near, off)
    e, i = cKDTree(points[clean]).query(points, k=32, workers=8)
    mean = lambda c, far: (c / (far + 0.002)[..., None]).sum(1) / (1 / (far + 0.002)).sum(1, keepdims=True)
    paint = mean(hair_colours[j], d)
    if np.any(off):  # far below the photographed ends, where the background shines through, the colour of the hair further up
        off = np.asarray(off)
        k = np.flatnonzero(off > 0)
        wide = hair_colours[cKDTree(hair).query(points[k], k=min(400, len(hair)), workers=8)[1]].mean(1).clip(*np.percentile(hair_colours, (25, 75), axis=0))
        paint[k] += (wide - paint[k]) * off[k, None]
    return near, paint * near[:, None] + mean(colours[clean][i], e) * (1 - near)[:, None]


def without_cloth(colours, hair, cloth):
    """Colours of the new hair without the hue of the garment that shines through its thin edge, and no lighter there than hair usually is.
    hair, cloth: samples of both. Every hue that the hair has itself stays: when the garment looks like the hair nothing changes"""
    share = lambda c: c / np.maximum(c.sum(-1, keepdims=True), 1e-3)
    h = np.median(share(hair), 0)
    way = np.median(share(cloth), 0) - h
    length = max((way**2).sum(), 1e-6)
    along = lambda c: (share(c) - h) @ way / length
    own = max(np.percentile(along(hair[hair.sum(1) > 0.15]), 95), 0.0)
    if own > 0.5:
        return colours
    t = along(colours)
    much, light = smooth((t - own) / 0.1), colours.sum(-1)
    light = light - much * np.clip(2 * t, 0, 1) * np.maximum(light - np.median(hair.sum(1)), 0)
    return np.clip((share(colours) - way * (t * much)[..., None]) * light[..., None], 0, 1)


def own_faces(faces, hair):
    """(the faces of the garment and the skin, those that are all hair)"""
    own = hair[faces].all(1)
    return faces[~own], faces[own]


def hair_material(d, of):
    """The generated hair that stays visible keeps the texture of the body (material `of`) but shines like the new hair beside it. Returns the index of the new material"""
    texture = d["materials"][of]["pbrMetallicRoughness"]["baseColorTexture"]
    d["materials"].append(
        {
            "name": "generated_hair",
            "pbrMetallicRoughness": {"baseColorTexture": dict(texture), "metallicFactor": 0, "roughnessFactor": 0.9},
            "extensions": {"KHR_materials_specular": {"specularFactor": 0.25}},
        }
    )
    return len(d["materials"]) - 1


def small_holes(quads, points, keep, size=0.07):
    """Which of the faces that are taken away (~keep) form a hole of less than `size` in the middle of the rest"""
    gone = np.flatnonzero(~keep)
    if not len(gone):
        return np.zeros(len(quads), bool)
    q = quads[gone]
    part = connected_components(coo_matrix((np.ones(3 * len(q)), (q[:, [0, 0, 0]].ravel(), q[:, 1:].ravel())), shape=(len(points),) * 2), directed=False)[1][q[:, 0]]
    low, high = np.full((part.max() + 1, 3), np.inf), np.full((part.max() + 1, 3), -np.inf)
    for k in range(4):
        np.minimum.at(low, part, points[q[:, k]])
        np.maximum.at(high, part, points[q[:, k]])
    small = (high - low).max(1) < size
    small[part[border(quads, len(points))[q].any(1)]] = False  # the end of the surface is no hole
    out = np.zeros(len(quads), bool)
    out[gone[small[part]]] = True
    return out


def up_to_the_eyes(height, eyes, over=0.01, fade=0.03):
    """How much of the paint of the neck long hair takes at this height (m). Higher up the front picture shows the hair and its parting; the pictures from the sides, which the neck
    is painted from, have skin there"""
    return 1 - smooth((height - eyes - over) / fade)


def calm_edge(points, quads, where, rounds=30, reach=10):
    """The faces of the sheet of hair are taken away one by one, which leaves an edge like a saw. Only `where`: it becomes a smooth line, and what lies next to it follows"""
    e = np.sort(np.concatenate([quads[:, [k, (k + 1) % 4]] for k in range(4)]), 1)
    e, used = np.unique(e, axis=0, return_counts=True)

    def beside(e):
        a = coo_matrix((np.ones(2 * len(e)), (e.ravel(), e[:, ::-1].ravel())), shape=(len(points),) * 2).tocsr()
        return a, np.maximum(np.asarray(a.sum(1)), 1)

    (line, count), (sheet, many) = beside(e[used == 1]), beside(e)
    edge = np.zeros(len(points), bool)
    edge[e[used == 1]] = True
    moved = edge & where
    out = points.copy()
    for _ in range(rounds):
        out[moved] = 0.5 * out[moved] + 0.5 * (line[moved] @ out) / count[moved]
    step = out - points
    step *= np.minimum(1, 0.01 / np.maximum(np.linalg.norm(step, axis=1, keepdims=True), 1e-9))
    rest = where & ~edge
    for _ in range(reach):
        step[rest] = 0.9 * (sheet[rest] @ step) / many[rest]
    return points + step


def whole_neck(old, new, clean, blur):
    """Long hair hides most of the neck from the side pictures: they show strips of it, and each strip ends with a step. The generated neck is whole. It keeps its own picture and takes only
    the tone of the strips, changing over centimetres. old, new: colours of the points now and as the pictures want them; clean: 1 where the old colour is skin; blur: mean over a few
    centimetres. -> change of tone per point: the colour becomes (old + 0.02) * exp(change) - 0.02"""
    step = np.log(np.maximum(new, 0) + 0.02) - np.log(np.maximum(old, 0) + 0.02)
    weight = np.maximum(blur(clean * 1.0), 1e-6)
    return np.stack([blur(clean * step[:, k]) / weight for k in range(3)], 1)
