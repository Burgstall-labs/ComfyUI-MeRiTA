"""The rim of the photographed hair: loose crumbs of generated hair go, hair that stands off the skin takes no skin colour."""

import cv2
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

SMALL = 4.0e-4  # m2, a piece of hair on its own that is smaller than this is a crumb of the generated hair
LIES, STANDS = 1.0e-3, 3.0e-3  # m above the skin
BESIDE = 4.5e-3  # m, skin this near to the hair goes under its edge
CHIP = 0.5e-4  # m2
HAZE = 4.0  # mm, of half white hair around the background that shows between locks
sm = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))


def crumbs(points, quads, share, small=SMALL):
    """Number of the small piece each point of the hair body belongs to, or -1. Such a piece hangs together with the rest only through its thin rim. share: 1 for real hair, 0 for the rim under the skin"""
    out = np.full(len(points), -1)
    q = quads[(share > 0.7)[quads].all(1)]
    if not len(q):
        return out
    e = np.concatenate([q[:, [k, (k + 1) % 4]] for k in range(4)])
    n, piece = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(points),) * 2), directed=False)
    area = np.linalg.norm(np.cross(points[q[:, 2]] - points[q[:, 0]], points[q[:, 3]] - points[q[:, 1]]), axis=1) / 2
    area = np.bincount(piece[q[:, 0]], weights=area, minlength=n)
    area[area.argmax()] = 0
    out[q] = np.where((area > 0) & (area < small), np.arange(n), -1)[piece[q]]
    return out


def around(points, crumb, rest, reach=6e-3):
    """The crumb and its own rim: the points that lie within reach of the crumb and nearer to it than to the rest of the hair"""
    d = cKDTree(crumb).query(points, distance_upper_bound=reach, workers=8)[0]
    return np.isfinite(d) & (d < cKDTree(rest).query(points, workers=8)[0])


def skin_shines_through(height):
    """1 for hair that lies on the skin: past its photographed edge it shows the photographed skin. 0 for a lock that stands off: that stays hair to its end"""
    return 1 - sm((height - LIES) / (STANDS - LIES))


def stands_clear(height, to_lump):
    """1 for hair that takes the colour of thick hair: a lock that stands off the skin, and a generated lump that hangs past the photographed edge. Of the hair at that edge the
    portraits show the skin through it; on the lump that would be a light band with dark hair on both sides. height: m above the skin; to_lump: m to the nearest such lump"""
    return np.maximum(sm((height - 0.004) / 0.006), 1 - sm((to_lump - 0.004) / 0.008))


def forehead_lumps(points, low, off_skin, hair_share, eyes_y, high=0.013, around=0.008):
    """which of the points that hang past the photographed hairline (low) are a flat lump on the forehead or the temple: no more than `high` m off the skin, also all around, and no
    portrait shows hair there. It is pressed onto the head and painted as skin, or the hairline would end in a dark roll on a bare forehead"""
    lump = low & (points[:, 1] > eyes_y + 0.015) & (hair_share < 0.5)
    if not lump.any():
        return lump
    i, all_ = np.flatnonzero(lump), np.flatnonzero(low)
    tallest = [off_skin[all_[j]].max() for j in cKDTree(points[all_]).query_ball_point(points[i], around, workers=8)]
    lump[i] = np.array(tallest) < high
    return lump


def slope(to_lump, off_skin, rise=0.4):
    """How far (m) flat hair next to a pressed lump goes down: it rises from the skin at the hairline instead of ending there in a step. to_lump: m to the nearest pressed point"""
    return np.maximum(off_skin - 0.0005 - rise * to_lump, 0) * (1 - sm((to_lump - 0.015) / 0.012))


def photo_share(mm):
    """How much of the photograph the skin takes at this distance (mm) from the photographed hair"""
    return (1 - sm((mm - 2.0) / 2.5)).astype("f4")


def face_goes_on(points, colours, face, face_colours, start=2e-3, end=8e-3):
    """Next to the new face the skin has the colour of the face there and only then that of the photograph, which may show a lock of hair where the head has none: that would end
    at the face as a patch with a sharp edge"""
    if not len(face):
        return colours
    d, j = cKDTree(face).query(points, k=min(6, len(face)), workers=8)
    d, j = d.reshape(len(points), -1), j.reshape(len(points), -1)
    w = 1 / (d + 5e-4) ** 2
    near = (face_colours[j] * w[..., None]).sum(1) / w.sum(1)[:, None]
    share = 1 - sm((d[:, :1] - start) / (end - start))
    return colours * (1 - share) + near * share


def before_face(points, face, normals, near=2.5e-3, far=20e-3, beside=4e-3):
    """Points that stand clear of the new face, before it and not only beside its edge (m)"""
    if not len(face):
        return np.zeros(len(points), bool)
    way = points - face[(j := cKDTree(face).query(points, workers=8)[1])]
    height = (way * normals[j]).sum(1)
    return (height > near) & (height < far) & (np.linalg.norm(way - height[:, None] * normals[j], axis=1) < beside)


def loose(points, faces, kept, small=SMALL):
    """Triangles that hang on nothing after a cut: they are in a small piece now and were in a larger one before. Points at the same place are one point, whatever part they belong to"""
    same = np.unique((points * 1e5).round().astype("i8"), axis=0, return_inverse=True)[1].ravel()[faces]
    size = np.linalg.norm(np.cross(points[faces[:, 1]] - points[faces[:, 0]], points[faces[:, 2]] - points[faces[:, 0]]), axis=1) / 2

    def piece_area(use):
        e = np.r_[same[use][:, :2], same[use][:, 1:]]
        n, piece = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(same.max() + 1,) * 2), directed=False)
        of = piece[same[:, 0]]
        return np.bincount(of[use], weights=size[use], minlength=n)[of]

    return kept & (piece_area(kept) < small) & (piece_area(np.ones(len(faces), bool)) >= small)


def press_beside(up, distance, share):
    """How far the skin beside the hair moves inwards (m). Its large triangles cross the edge of the hair body nearly parallel and would end in a zigzag. up: height over the hair, share: 1 for real hair"""
    return np.where((distance < BESIDE) & (share > 0.7) & (up < STANDS), np.maximum(up + 0.8e-3, 0), 0)


def chips(points, quads, height, small=CHIP):
    """Points of a surface (quads or triangles) that come through another one in a small spot of their own. height: over the other surface, inf beside it"""
    out = np.zeros(len(points), bool)
    q = quads[(height > 0)[quads].any(1)]
    if not len(q):
        return out
    n = q.shape[1]
    e = np.concatenate([q[:, [k, (k + 1) % n]] for k in range(n)])
    n, piece = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(points),) * 2), directed=False)
    area = sum(np.linalg.norm(np.cross(points[q[:, k]] - points[q[:, 0]], points[q[:, k + 1]] - points[q[:, 0]]), axis=1) for k in range(1, q.shape[1] - 1)) / 2
    area = np.bincount(piece[q[:, 0]], weights=area, minlength=n)
    out[q] = (area[piece[q[:, 0]]] < small)[:, None]
    return out & (height > 0) & np.isfinite(height)


def rooted(shows_skin):
    """Share of strands that grow on each quad: a strand has the colour of its root, so none where the hair body shows skin. shows_skin: (quads, 4)"""
    return 1 - sm(shows_skin.max(1) / 0.3)


def ragged(faces, cut, behind):
    """Triangles left at the edge of a cut whose corners all have the hair body behind them (behind: per point)"""
    edge = np.zeros(len(behind), bool)
    edge[faces[cut]] = True
    return ~cut & edge[faces].any(1) & behind[faces].all(1)


def sink(height):
    """How far hair goes inwards that lies level with the face (m): its large quads would come through between their corners"""
    return np.where((height > -1.0e-3) & (height < 0.3e-3), height + 1.5e-3, 0)


def under_face(points, quads, face, out):
    """Small spots of the hair body that come through the face (points and normals) go 2 mm under it; -> the points, which of them moved"""
    j = cKDTree(face).query(points, workers=8)[1]
    way = points - face[j]
    up = (way * out[j]).sum(1)
    over = (np.linalg.norm(way - up[:, None] * out[j], axis=1) < 0.004) & (np.abs(up) < 0.006)
    spot = chips(points, quads, np.where(over, up, np.inf))
    return points - out[j] * (np.where(spot, up + 0.002, 0))[:, None], spot


def astray(strands, sheet, room):
    """Strands that leave the hair body: past its rim they would go on straight into the air. strands: (n, m, 3); sheet: points of the hair body; room: how far each may stand off it (m)"""
    far = cKDTree(sheet).query(strands.reshape(-1, 3), workers=8)[0].reshape(strands.shape[:2])
    return far.max(1) > room


def broad(normals, mean, rounds=60):
    """The direction in which the hair faces at large, without its curls. By it a place chooses its portrait: the side of a curl over the forehead would otherwise take its colour from a side
    portrait, where the background or the skin lies behind the same curl. mean: gives every point the mean of its neighbours"""
    for _ in range(rounds):
        normals = 0.5 * normals + 0.5 * mean(normals)
    return normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-9)


def turns_back(paths):
    """Strands that go to and fro instead of along the hair, as in a narrow crease of the hair body, where they stand out as a tuft. paths: strands x points x 3"""
    length = np.linalg.norm(np.diff(paths, axis=1), axis=2).sum(1)
    return np.linalg.norm(paths[:, -1] - paths[:, 0], axis=1) < 0.75 * length


def bare(hair, ground, px, least=5.0):
    """The skin of the picture: neither hair nor background, and no thin band between the two"""
    size = int(least * px) | 1
    return cv2.morphologyEx((~hair & ~ground).astype("u1"), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))) > 0


def sure_hair(picture, hair, ground, px, reach=6.0, apart=0.15):
    """The mask of the hair without the skin at its edge. A mask is not exact to the pixel, and what it takes from the forehead would stand on the hair as a crumb of skin.
    Within `reach` mm of the skin a pixel is hair when its colour is nearer to the hair further in than to the skin beside it; hair of the colour of the skin keeps its mask.
    The skin in the shadow of the hair is as dark as hair, so the hue alone tells it as well, where the hues of the two differ, as with grey hair."""
    skin = bare(hair, ground, px)
    if not (hair.any() and skin.any()):
        return hair.copy()
    far = lambda x: cv2.distanceTransform((~x).astype("u1"), cv2.DIST_L2, 5) / px
    to_skin, to_hair = far(skin), far(hair)
    even = cv2.GaussianBlur(picture.astype("f4"), (0, 0), max(0.2 * px, 0.6))

    def around(which):
        w = which.astype("f4")
        full = [(cv2.GaussianBlur(even * w[..., None], (0, 0), s * px), cv2.GaussianBlur(w, (0, 0), s * px)[..., None]) for s in (reach, 3 * reach)]
        near = full[0][1] > 0.02
        return np.where(near, full[0][0] / np.maximum(full[0][1], 1e-6), full[1][0] / np.maximum(full[1][1], 1e-6)), full[1][1][..., 0] > 1e-3

    inside, known = around(hair & (to_skin > reach / 2))
    beside, seen = around(skin & (to_hair > 1.0) & (to_hair < 2 * reach))

    def nearer(pixel, here, there, apart):
        way = here - there
        long_ = (way**2).sum(-1)
        return (long_ > apart**2) & (((pixel - there) * way).sum(-1) < 0.5 * long_)

    hue = lambda x: (x + 0.02) / (x + 0.02).sum(-1, keepdims=True)
    return hair & ~((to_skin < reach) & known & seen & (nearer(even, inside, beside, apart) | nearer(hue(even), hue(inside), hue(beside), 0.06)))


def thin(picture, hair, ground, px, reach=15.0, apart=0.07, chin=None):
    """Hair so thin that the skin under it colours it, within `reach` mm of the skin: rightly so in the photograph, but on a lock that stands off the skin it would be a red patch.
    Told by the hue against that of all the hair and of the skin beside it; hair with nearly the hue of the skin has no such places.
    chin: row of the chin, for long hair: below it most of what lies beside the hair is the garment"""
    skin = bare(hair, ground, px)
    far = lambda x: cv2.distanceTransform((~x).astype("u1"), cv2.DIST_L2, 5) / px
    if not (hair.any() and skin.any()):
        return np.zeros_like(hair)
    to_skin = far(skin)
    deep, beside = hair & (to_skin > reach), skin & (far(hair) < reach)
    if chin is not None:
        beside[int(max(chin, 0)) :] = False
        if not beside.any():
            return np.zeros_like(hair)
    deep = deep if deep.sum() > 0.1 * hair.sum() else hair
    even = cv2.GaussianBlur(picture.astype("f4"), (0, 0), max(0.2 * px, 0.6)) + 0.02
    hue = even / even.sum(-1, keepdims=True)
    own, other = np.median(hue[deep], 0), np.median(hue[beside], 0)
    way = own - other
    long_ = (way**2).sum()
    if long_ < apart**2:
        return np.zeros_like(hair)
    return hair & (to_skin < reach) & ((hue - other) @ way < 0.5 * long_)


def as_white_as(light, ground):
    """Where a picture is as light as its background, also in a gap that the hair closes all around"""
    return light > 0.93 * np.median(light[ground]) if ground.any() else np.zeros(light.shape, bool)


def shines_through(light, hair, ground, px, deep=25.0, chin=None):
    """Where the white background shines through the hair: within `deep` mm of the outline, lighter than nearly all hair further in. Light hair that is nearer to the skin than to the
    outline is grey hair at the forehead or the temple, unless it is nearly as light as the background or within 10 mm of it: a fringe seen from the side has the background right behind it. light: brightness of the picture; chin: its row. Below it no hair grows
    out of the skin: what is light there, between the neck and the hair that hangs before it, is background, and so are the gaps between the locks next to it, further in"""
    far = lambda x: cv2.distanceTransform((~x).astype("u1"), cv2.DIST_L2, 5) / px if x.any() else np.full(x.shape, 1e3, "f4")
    out = far(ground)
    inner = hair & (out > deep)
    limit = np.percentile(light[inner], 97) if inner.sum() > 5000 else 1.0
    # and against the hair next to it: a light temple says nothing about the crown
    near = (hair & (out > deep / 2)).astype("f4")
    mean, square, full = (cv2.GaussianBlur(x * near, (0, 0), 0.6 * deep * px) for x in (light, light**2, np.ones_like(light)))
    mean, square = mean / np.maximum(full, 1e-6), square / np.maximum(full, 1e-6)
    limit = np.where(full > 1e-3, np.minimum(limit, mean + 3 * np.sqrt(np.maximum(square - mean**2, 0)) + 0.05), limit)
    # light strands of grey hair are no background: as far above the middle as the dark ones are below it, and some more
    middle, dark = np.percentile(light[hair], [50, 16]) if hair.any() else (1.0, 1.0)
    limit = np.maximum(limit, min(middle + 2.5 * (middle - dark), 0.9 * (np.median(light[ground]) if ground.any() else 1.0)))
    bright = hair & (out < deep) & (cv2.GaussianBlur(light, (0, 0), 1.0) > limit)
    grey = (out > 10.0) & (far(bare(hair, ground, px)) < out) & (cv2.GaussianBlur(light, (0, 0), 1.0) < 0.8 * (np.median(light[ground]) if ground.any() else 1.0))
    if chin is not None:
        chin = max(int(chin), 0)
        grey[chin:] = False
        # from one gap to the next, up to 8 mm between them; a highlight in the middle of the hair has no gap beside it
        light_ = hair & (cv2.GaussianBlur(light, (0, 0), 1.0) > limit)
        light_[:chin] = False
        reach = 2 * int(round(4.0 * px)) + 1
        parts = cv2.connectedComponents(cv2.dilate((light_ | (bright & ~grey)).astype("u1"), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (reach, reach))))[1]
        bright = bright | (light_ & (out < 2 * deep) & np.isin(parts, np.unique(parts[bright & ~grey])))
        # and it fades into the single hairs around it
        size = 2 * int(round(HAZE * px)) + 1
        around_ = cv2.dilate(bright.astype("u1"), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))) > 0
        around_[:chin] = False
        bright = bright | (around_ & hair & (out < 2 * deep))
    return cv2.dilate((bright & ~grey).astype("u1"), np.ones((5, 5))) > 0


def front_first(share, front, to_face, near=0.02, times=6.0):
    """The share of every portrait in the colour of the hair (points x portraits), with the front portrait before the side ones beside the face: the face has its colours from the front
    portrait, and two portraits never agree to the hair where the hair begins. to_face: m to the skin of the face"""
    share = share.copy()
    share[:, front] *= 1 + (times - 1) * (1 - sm(np.asarray(to_face) / near))
    return share / share.sum(1, keepdims=True)
