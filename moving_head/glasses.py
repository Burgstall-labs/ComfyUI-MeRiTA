"""Glasses: taken off the face, where every expression would stretch them, and put back as a stiff part of their own on the head bone.

The portraits show them from the front and from both sides; the frame is what differs from the same portrait without glasses."""

from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt as edt, label, map_coordinates
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rn

from . import flat_uv, gnm, say
from .glb_edit import Writer, accessor, image, load
from .head_mesh import head_joint
from .long_hair import settle
from .raster import raster
from .texels import Texels
from .under_hair import moving_skin

SIZE = 1024
STEP = 0.4  # mm between the points of the frame
SHADOW = 20  # pixels beside them that they darken in a portrait
THICKEST, THINNEST = 3.6, 1.2  # mm, of the frame from front to back
CLEAR = 1.0  # mm between the frame and the skin
LENS = 0.3  # of one half of the glasses: less than that is no lens but an eye behind a dark one
smooth = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))
unit = lambda x: x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


# ---- the portraits


def worn(masks):
    """masks: view name -> what was found when asked for glasses. Eyes are sometimes taken for them; those are small and not seen from the side"""
    front = masks["front"]
    return bool(front.sum() > 0.008 * front.size and np.ptp(np.flatnonzero(front.any(0))) > 0.2 * front.shape[1] and max(masks["right"].sum(), masks["left"].sum()) > 0.002 * front.size)


def without_glasses(photo, bare, mask):
    """The portrait with the place of the glasses taken from the same portrait without them"""
    away = edt(~mask)
    guess = np.array([1.0, 0, 0])
    s = settle(bare, photo, guess, away < SHADOW)
    bare = cv2.warpAffine(bare, np.array([[s[0], 0, s[1]], [0, s[0], s[2]]]), photo.shape[1::-1], flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    a, b = np.log(photo.astype("f4") / 255 + 0.03), np.log(bare.astype("f4") / 255 + 0.03)
    # the skin around the glasses gives the tone
    ring = ((away > SHADOW) & (away < SHADOW + 60) & (np.abs(a - b).max(2) < 0.35)).astype("f4")
    wide = lambda x: cv2.GaussianBlur(x, (0, 0), 30)
    usual = np.median((a - b)[ring > 0], 0) if ring.any() else 0.0
    known = smooth(wide(ring) / 0.05)[..., None]
    tone = wide((a - b) * ring[..., None]) / np.maximum(wide(ring), 1e-3)[..., None] * known + usual * (1 - known)
    share = (1 - smooth((away - SHADOW) / 25))[..., None]
    out = np.exp(a) * (1 - share) + np.exp(b + tone) * share - 0.03
    return (out * 255).round().clip(0, 255).astype("u1"), bare


def take_off(portraits, bare, masks):
    """bare: the same portraits without glasses, made from them. Returns the glasses, with the portraits to go on with under "clean\""""
    out = {"portraits": portraits, "masks": masks, "clean": {}, "bare": {}}
    for n in portraits:
        out["clean"][n], out["bare"][n] = without_glasses(portraits[n], bare[n], masks[n]) if masks[n].any() else (portraits[n], portraits[n])
    return out


# ---- cameras and surfaces


def cameras(first):
    """view name -> camera of the portrait. Heights are in the unit of the fitted head"""
    fit, photo = np.load(f"{first}/fit.npz"), np.load(f"{first}/photo_fit.npz")
    R, t, s = fit["R"], fit["t"], float(fit["s"])
    middle, far = photo["c0"], float(photo["D"])
    views = {}
    for name, p in zip(photo["names"], photo["P"]):
        turn, scale = Rn.from_rotvec(p[:3]).as_matrix(), np.exp(p[3])

        def project(x, p=p, turn=turn, scale=scale):
            y = ((x - t) @ R / s - middle) @ turn.T
            k = scale / (1 - y[:, 2] / far)
            return np.stack((y[:, 0] * k + p[4], -y[:, 1] * k + p[5]), 1), y[:, 2]

        def place(xy, height, p=p, turn=turn, scale=scale):
            k = scale / (1 - height / far)
            y = np.stack(((xy[:, 0] - p[4]) / k, -(xy[:, 1] - p[5]) / k, height), 1)
            return (y @ turn + middle) * s @ R.T + t

        views[str(name)] = SimpleNamespace(project=project, place=place, axes=R @ turn.T, px=float(scale) / s / 1000, mm=1 / (s * 1000))
    return views


def depth_map(view, points, faces):
    xy, z = view.project(points)
    face, share = raster(xy[faces], z[faces], SIZE, SIZE)
    out = np.full((SIZE, SIZE), np.nan)
    k = face >= 0
    out[k] = (z[faces[face[k]]] * share[k]).sum(1)
    return out


def highest(view, d, b, mask, every=3):
    """The depth map of the face of the character d, b over its whole animation: the cheeks rise in a laugh. None without a moving face"""
    moving = moving_skin(d, b)
    if moving is None:
        return None
    rows, columns = np.flatnonzero(mask.any(1)), np.flatnonzero(mask.any(0))
    out = np.full((SIZE, SIZE), np.nan)
    for q in moving[0]:
        points, faces = accessor(d, b, q["attributes"]["POSITION"]).astype("f8"), accessor(d, b, q["indices"]).reshape(-1, 3).astype(int)
        xy = view.project(points)[0]
        near = ((xy > [columns[0] - 80, rows[0] - 80]) & (xy < [columns[-1] + 80, rows[-1] + 80])).all(1)
        used, faces = np.unique(faces[near[faces].all(1)], return_inverse=True)
        if not len(used):
            continue
        faces = faces.reshape(-1, 3)
        targets = np.stack([accessor(d, b, t["POSITION"])[used] for t in q["targets"]]).astype("f4")
        for w in moving[1][::every]:
            out = np.fmax(out, depth_map(view, points[used] + np.tensordot(w, targets, 1), faces))
    return out


def lean(down, need, most):
    """How far the lower edge of the glasses stands out more than the upper one, so that rising cheeks stay behind them. down: 0 at the upper edge, 1 at the lower one; need: how far each place has to go out"""
    k = np.isfinite(need) & (down > 0.4)
    return float(np.clip(np.percentile(need[k] / down[k], 99), 0, most)) if k.any() else 0.0


def sample(picture, xy):
    n = len(xy)
    rows = -(-n // 8192)
    g = np.zeros((rows * 8192, 2), "f4")
    g[:n] = xy
    g = g.reshape(rows, 8192, 2)
    return cv2.remap(picture, g[..., 0], g[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).reshape(rows * 8192, -1)[:n]


def fitted(basis, z, scale):
    """Least squares that does not follow what lies further off than about 3 scales -> (coefficients, median error)"""
    w = np.ones(len(z))
    for _ in range(12):
        c = np.linalg.lstsq(basis * w[:, None], z * w, rcond=None)[0]
        e = np.abs(basis @ c - z)
        w = 1 / (1 + (e / max(scale, 1.5 * np.median(e))) ** 2)
    return c, float(np.median(e))


# ---- off the generated head


def level(src, first, glasses, warp, models, out):
    """Lay the generated glasses flat onto the head and paint the place like the portraits without glasses"""
    d, b = load(src)
    p = d["meshes"][0]["primitives"][0]
    a = p["attributes"]
    V, N = (accessor(d, b, a[k]).astype("f8") for k in ("POSITION", "NORMAL"))
    F = accessor(d, b, p["indices"]).reshape(-1, 3).astype(int)
    groups, views = np.load(f"{first}/groups.npz"), cameras(first)
    skin = np.load(warp)["v"]
    tri = gnm.shape(models).triangles
    normal = np.zeros_like(skin)
    c = np.cross(skin[tri[:, 1]] - skin[tri[:, 0]], skin[tri[:, 2]] - skin[tri[:, 0]])
    for k in range(3):
        np.add.at(normal, tri[:, k], c)
    outside = np.flatnonzero(groups["skin_exterior"] & ~groups["ears"])
    ids = np.flatnonzero(V[:, 1] > skin[groups["chin_region"]][:, 1].min())
    X = V[ids]
    j = outside[cKDTree(skin[outside]).query(X, workers=8)[1]]
    off = ((X - skin[j]) * unit(normal[j])).sum(1)
    on, face = np.zeros(len(ids), bool), groups["hockey_mask"][j]
    heads = F[np.isin(F, ids).all(1)]
    for n, view in views.items():
        mask = glasses["masks"][n]
        if not mask.any():
            continue
        xy, z = view.project(X)
        q = np.clip(np.round(xy).astype(int), 0, SIZE - 1)
        away = edt(~mask)[q[:, 1], q[:, 0]] / view.px
        top = depth_map(view, V, heads)
        front = z > np.nan_to_num(top[q[:, 1], q[:, 0]], nan=-9) - 14 * view.mm
        # before the face there is nothing else, so their back and a molten rim go too; at the temples hair lies under them
        on |= (z > np.median(view.project(skin[outside])[1])) & np.where(face & (off > 0.0025), away < 5, (away < 1.5) & front)
    ear = cKDTree(skin[groups["ears"]]).query(X, workers=8)[0] < 0.004
    on &= (off > 0.0008) & (off < 0.045) & ~ear
    if not on.any():
        return {"generated_glasses": 0}
    # what stands before the face goes onto it, the rest follows its surroundings
    _, weld = np.unique(np.round(X, 6), axis=0, return_inverse=True)
    weld = weld.ravel()
    count = weld.max() + 1
    row = np.full(len(V), -1)
    row[ids] = np.arange(len(ids))
    f = weld[row[heads]]
    place = np.zeros((count, 3))
    place[weld] = X
    free, front = np.zeros(count, bool), np.zeros(count, bool)
    free[weld[on]] = True
    front[weld[on & face]] = True
    flat = X - unit(normal[j]) * off[:, None]
    place[weld[on & face]] = flat[on & face]
    loose = free & ~front
    edges = np.concatenate((f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]))
    graph = coo_matrix((np.ones(2 * len(edges)), (edges.ravel(), edges[:, ::-1].ravel())), shape=(count, count)).tocsr()
    graph.data[:] = 1
    if loose.any():
        # an island that touches nothing that stays goes onto the skin as well
        i = np.flatnonzero(loose)
        degree = np.asarray(graph[i].sum(1)).ravel()
        A = diags(degree + 1e-6) - graph[i][:, i]
        first_flat = np.zeros((count, 3))
        first_flat[weld] = flat
        rhs = graph[i][:, np.flatnonzero(~loose)] @ place[~loose] + 1e-6 * first_flat[i]
        solve = splu(A.tocsc())
        place[i] = np.stack([solve.solve(rhs[:, k]) for k in range(3)], 1)
    new = V.copy()
    new[ids] = place[weld]
    cross = np.cross(place[f[:, 1]] - place[f[:, 0]], place[f[:, 2]] - place[f[:, 0]])
    turned = np.stack([np.bincount(f.ravel(), np.repeat(cross[:, k], 3), count) for k in range(3)], 1)
    changed = free | (graph @ free > 0)
    k = changed[weld] & (np.linalg.norm(turned[weld], axis=1) > 0)
    N[ids[k]] = unit(turned[weld[k]])
    # paint: every texel of the levelled part from the portraits that see it
    uv = accessor(d, b, a["TEXCOORD_0"]).astype("f8")
    material = d["materials"][p["material"]]["pbrMetallicRoughness"]
    picture = np.asarray(image(d, b, d["textures"][material["baseColorTexture"]["index"]]["source"]).convert("RGB")).astype("f4") / 255
    high, wide = picture.shape[:2]
    meant = np.zeros(len(F), bool)
    moved = np.zeros(len(V), bool)
    moved[ids] = free[weld]
    meant[moved[F].any(1)] = True
    sheet = Texels(uv[F] * [wide, high], flat_uv.pressed_ones(uv, V, F, picture.shape), wide, high)
    clean = {n: glasses["clean"][n].astype("f4") / 255 for n in views}
    for y, x, g, share in sheet.places(meant):
        P, way = (new[F[g]] * share[..., None]).sum(1), unit((N[F[g]] * share[..., None]).sum(1))
        w = np.stack([np.maximum(way @ view.axes[:, 2], 0) ** 3 + 1e-6 for view in views.values()], 1)
        colour = sum(sample(clean[n], view.project(P)[0]) * w[:, i : i + 1] for i, (n, view) in enumerate(views.items())) / w.sum(1, keepdims=True)
        amount = (moved[F[g]] * share).sum(1)[:, None]
        picture[y, x] = picture[y, x] * (1 - amount) + colour * amount
    w = Writer(d, b)
    a["POSITION"], a["NORMAL"] = w.accessor(new.astype("f4"), "VEC3", 34962, True), w.accessor(N.astype("f4"), "VEC3", 34962)
    material["baseColorTexture"] = dict(material["baseColorTexture"], index=w.png(Image.fromarray((picture * 255).round().clip(0, 255).astype("u1"))))
    w.save(out)
    return {"generated_glasses": int(free.sum())}


# ---- the new part


def side_area(mask, side):
    return mask[:, side(np.arange(mask.shape[1]))].sum()


def frame_and_lenses(photo, bare, mask, px):
    """The frame is darker, lighter or of another colour than the face behind it; what is framed by it is a lens.
    Dark lenses differ from the face as much as the frame does, except at the dark eyes: they stay one piece with the frame, as the portrait shows them"""
    differs = cv2.GaussianBlur(np.abs(photo.astype("f4") - bare).mean(2), (0, 0), 0.8)
    limit = cv2.threshold(differs[mask].clip(0, 255).astype("u1").reshape(-1, 1), 0, 255, cv2.THRESH_OTSU)[0]
    part, count = label(cv2.morphologyEx(((differs > limit) & mask).astype("u1"), cv2.MORPH_CLOSE, np.ones((3, 3))))
    frame = part == 1 + np.argmax(np.bincount(part.ravel())[1:]) if count else mask
    r = max(int(round(1.2 * px)), 1)
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    inside = cv2.morphologyEx((mask & ~frame & (edt(mask) > 0.5 * px)).astype("u1"), cv2.MORPH_OPEN, disc)
    part, count = label(inside)
    lenses = np.zeros_like(mask)
    middle = np.flatnonzero(mask.any(0))[[0, -1]].mean()
    for side in (lambda x: x < middle, lambda x: x >= middle):  # one on each side of the nose
        best = max(((part == k).sum(), k) for k in range(1, count + 1) if side(np.nonzero(part == k)[1].mean())) if any(
            side(np.nonzero(part == k)[1].mean()) for k in range(1, count + 1)
        ) else (0, 0)
        if best[0] > max(60 * px**2, LENS * side_area(mask, side)):
            hull = cv2.morphologyEx((part == best[1]).astype("u1"), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (6 * r + 1, 6 * r + 1)))
            lenses |= hull > 0
    return mask & ~lenses, lenses


def distance_inside(mask):
    """Distance to the edge in pixels, positive inside, smooth"""
    big = cv2.resize(mask.astype("f4"), None, fx=3, fy=3, interpolation=cv2.INTER_LINEAR)
    big = cv2.GaussianBlur(big, (0, 0), 3) > 0.5
    return cv2.GaussianBlur(((edt(big) - edt(~big)) / 3).astype("f4"), (0, 0), 2)


def sheet_of(mask, px, step=STEP):
    """Points and four-cornered faces that fill a mask; points at the edge lie on it -> (xy, distance to the edge, faces)"""
    field = distance_inside(mask)
    rows, columns = np.flatnonzero(mask.any(1)), np.flatnonzero(mask.any(0))
    gx, gy = (np.arange(k[0] - 3, k[-1] + 4, step * px) for k in (columns, rows))
    y, x = np.meshgrid(gy, gx, indexing="ij")
    at = lambda f, x, y: map_coordinates(f, (3 * y + 1, 3 * x + 1), order=1, mode="nearest")
    dy, dx = np.gradient(field, 1 / 3)
    inside = at(field, x, y)
    used = np.zeros(np.array(x.shape) - 1, bool)
    for i in (slice(None, -1), slice(1, None)):
        for j in (slice(None, -1), slice(1, None)):
            used |= inside[i, j] > 0
    n = np.arange(x.size).reshape(x.shape)
    faces = np.stack((n[:-1, :-1], n[1:, :-1], n[1:, 1:], n[:-1, 1:]), -1)[used]
    keep, faces = np.unique(faces, return_inverse=True)
    xy, away = np.stack((x.ravel(), y.ravel()), 1)[keep], inside.ravel()[keep]
    out = away <= 0
    for _ in range(4):
        q = xy[out]
        g = np.stack((at(dx, *q.T), at(dy, *q.T)), 1)
        xy[out] = q - g * (at(field, *q.T) / np.maximum((g**2).sum(1), 0.25))[:, None]
    return xy, np.where(out, 0, away), faces.reshape(-1, 4)


def bar(view, mask, height, thick):
    """A stiff piece with round edges: points, normals, triangles and pixels. height: function of pixels; thick: mm"""
    xy, away, quads = sheet_of(mask, view.px)
    edge = away <= 0
    round_ = np.minimum(away / view.px / (thick / 2), 1)
    half = thick / 2 * np.sqrt(1 - (1 - round_) ** 2) * view.mm
    z = height(xy)
    back = np.where(edge, np.arange(len(xy)), len(xy) + np.cumsum(~edge) - 1)
    points = np.concatenate((view.place(xy, z + half), view.place(xy[~edge], (z - half)[~edge])))
    tri = np.concatenate((quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]))
    tri = tri[~edge[tri].all(1)]  # front and back would be the same
    faces = np.concatenate((tri, back[tri][:, ::-1]))
    faces = faces[(faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 2] != faces[:, 0])]
    way = np.cross(points[faces[:, 1]] - points[faces[:, 0]], points[faces[:, 2]] - points[faces[:, 0]])
    if (way[: len(tri)] @ view.axes[:, 2]).sum() < 0:
        faces, way = faces[:, ::-1], -way
    normals = unit(np.stack([np.bincount(faces.ravel(), np.repeat(way[:, k], 3), len(points)) for k in range(3)], 1))
    return points, normals, faces, np.concatenate((xy, xy[~edge]))


def quadratic(view, picture, where, both=True):
    """Height of the generated surface in the pixels `where` as a smooth function of the place in the picture -> (function, median error in mm)"""
    y, x = np.nonzero(where & np.isfinite(picture))
    if len(x) < 50:
        return None, np.inf
    m, s = np.array([x.mean(), y.mean()]), 200.0

    def basis(xy):
        u, v = ((xy - m) / s).T
        return np.stack((np.ones(len(u)), u, u**2, v, v * u) if both else (np.ones(len(u)), u, u**2), 1)

    c, error = fitted(basis(np.stack((x, y), 1)), picture[y, x], 1.0 * view.mm)
    return lambda xy: basis(xy) @ c, error / view.mm


def temple(view, mask, hinge, back, surface, skin, thick):
    """Height and pixels of the piece from the frame to the ear in a side view, or None"""
    (at, behind), (z, _) = view.project(np.stack((hinge, back)))
    way = np.sign(behind[0] - at[0])
    columns = np.arange(SIZE)
    part, count = label(mask & ((columns - at[0]) * way > -1.0 * view.px))
    if not count:
        return None
    part = part == 1 + np.argmax(np.bincount(part.ravel())[1:])
    used = np.flatnonzero(part.any(0))
    if len(used) < 15 * view.px:
        return None
    high = part[:, used].sum(0)
    usual = np.median(high)
    # next to the frame the rim hangs down from it
    top, low = part[:, used].argmax(0), SIZE - part[::-1, used].argmax(0)
    good = high < 1.4 * usual
    line = np.polyfit(used[good], low[good], 1)
    limit = np.where(good, low, np.minimum(low, np.polyval(line, used) + 0.5 * view.px))
    keep = np.zeros_like(part)
    keep[:, used] = part[:, used] & (np.arange(SIZE)[:, None] < limit)
    where = edt(keep) > 0.25 * usual
    where[:, np.abs(columns - at[0]) < 3 * view.px] = False
    fit, error = quadratic(view, surface, where, both=False)
    if fit is None or error > 2.5:
        fit = None
    y, x = np.nonzero(edt(keep) > 1)
    spots = np.stack((x, y), 1).astype(float)
    if fit is None:  # straight back from the hinge
        fit = lambda xy: np.full(len(xy), z)
    half = thick / 2 * view.mm
    centre = lambda xy: fit(xy) - half
    room = np.nanpercentile(skin[y, x] + 0.3 * view.mm - (centre(spots) - half), 90) if np.isfinite(skin[y, x]).any() else 0
    shift = np.clip(room, 0, 8 * view.mm)
    # it begins where the frame ends
    start = z - (fit(at[None])[0] - half + shift)
    ease = lambda xy: start * np.exp(-np.abs(xy[:, 0] - at[0]) / (12 * view.px))
    return keep, lambda xy: centre(xy) + shift + ease(xy)


def build(first, warp, generated, glasses, models, moving=None):
    """The parts of the new glasses: [(view, points, normals, triangles, pixels, mask)], lenses [(points, normals, triangles)], colour of the lenses and a report"""
    views, groups = cameras(first), np.load(f"{first}/groups.npz")
    skin = np.load(warp)["v"]
    tri = gnm.shape(models).triangles
    tri = tri[(groups["skin_exterior"] & ~groups["ears"])[tri].all(1)]
    d, b = load(generated)
    p = d["meshes"][0]["primitives"][0]
    V, F = accessor(d, b, p["attributes"]["POSITION"]).astype("f8"), accessor(d, b, p["indices"]).reshape(-1, 3).astype(int)
    F = F[(V[F][:, :, 1] > skin[groups["chin_region"]][:, 1].min()).all(1)]
    view, report = views["front"], {}
    mask = glasses["masks"]["front"]
    frame, lenses = frame_and_lenses(glasses["portraits"]["front"], glasses["bare"]["front"], mask, view.px)
    surface, face = depth_map(view, V, F), depth_map(view, skin, tri)
    core = edt(frame) > 0.5 * view.px
    height, error = quadratic(view, surface, core)
    report["frame_from_the_mesh_mm"] = round(error, 2)
    away = distance_inside(frame)[1::3, 1::3]
    width = 2 * np.percentile(away[away > 0], 90) / view.px
    thick = float(np.clip(0.8 * width, THINNEST, THICKEST))
    if error > 4:  # the generator left the glasses out: a level piece before the face
        height, _ = quadratic(view, np.where(np.isfinite(face), np.nanpercentile(face[core], 90), np.nan), core)
    else:
        # the temples begin at the ends of the frame: there the surface falls back
        y, x = np.nonzero(mask & np.isfinite(surface))
        fall = np.full(SIZE, np.nan)
        rest = (surface[y, x] - height(np.stack((x, y), 1).astype(float))) / view.mm
        for k in np.unique(x):
            fall[k] = np.median(rest[x == k])
        used = np.flatnonzero(np.isfinite(fall))
        middle = used.mean()
        steady = used[fall[used] > -4]
        ends = [steady[steady < middle].min(initial=int(middle)), steady[steady >= middle].max(initial=int(middle))]
        if ends[1] - ends[0] > 0.6 * (used[-1] - used[0]):
            frame[:, : ends[0]] = False
            frame[:, ends[1] + 1 :] = False
        report["ends_cut_mm"] = [round((ends[0] - used[0]) / view.px, 1), round((used[-1] - ends[1]) / view.px, 1)]
    y, x = np.nonzero(edt(frame) > 1)
    spots = np.stack((x, y), 1).astype(float)
    half = thick / 2 * view.mm
    room = face[y, x] + CLEAR * view.mm - (height(spots) - 2 * half)
    shift = float(np.clip(np.nanpercentile(room, 97), 0, 9 * view.mm))
    level = lambda xy: height(xy) - half + shift
    top, low = np.flatnonzero(mask.any(1))[[0, -1]]
    down = lambda xy: np.clip((xy[:, 1] - top) / max(low - top, 1), 0, 1)
    most = moving(view, mask) if moving else None
    out = 0.0
    if most is not None:
        ys, xs = np.nonzero(mask)
        all_ = np.stack((xs, ys), 1).astype(float)
        out = lean(down(all_), most[ys, xs] + 0.5 * view.mm - (level(all_) - half), 7 * view.mm)
    report["lower_edge_out_mm"] = round(out / view.mm, 1)
    centre = lambda xy: level(xy) + out * down(xy)
    report.update(frame_thick_mm=round(thick, 1), frame_moved_off_the_face_mm=round(shift / view.mm, 1), lens_mm2=round(float(lenses.sum()) / view.px**2))
    parts = [("front", *bar(view, frame, centre, thick), frame)]
    glass = []
    if lenses.any():
        grown = lenses | (edt(~lenses) < 0.6 * view.px)
        xy, _, quads = sheet_of(grown, view.px, 1.2)
        points = view.place(xy, centre(xy))
        faces = np.concatenate((quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]))
        way = np.cross(points[faces[:, 1]] - points[faces[:, 0]], points[faces[:, 2]] - points[faces[:, 0]])
        if (way @ view.axes[:, 2]).sum() < 0:
            faces, way = faces[:, ::-1], -way
        glass.append((points, unit(np.stack([np.bincount(faces.ravel(), np.repeat(way[:, k], 3), len(points)) for k in range(3)], 1)), faces))
    # how much light the lenses take away
    k = edt(lenses) > 2 * view.px
    through = np.ones(3) if not k.any() else np.clip((np.median(glasses["portraits"]["front"][k], 0) + 4) / (np.median(glasses["bare"]["front"][k], 0) + 4), 0.02, 1)
    columns = np.flatnonzero(frame.any(0))
    ends = []
    for c in columns[[0, -1]]:
        rows = np.flatnonzero(frame[:, np.clip(c, columns[0] + 2, columns[-1] - 2)])
        ends.append(np.array([c, rows.mean()], float))
    ends = np.array(ends)
    at = view.place(ends, centre(ends))
    for n in ("right", "left"):
        if not glasses["masks"][n].any():
            continue
        side = views[n]
        hinge = at[np.argmax(at @ side.axes[:, 2])]
        found = temple(side, glasses["masks"][n], hinge, hinge - 0.02 * view.axes[:, 2], depth_map(side, V, F), depth_map(side, skin, tri), thick)
        report[f"temple_{n}"] = found is not None
        if found is not None:
            parts.append((n, *bar(side, found[0], found[1], thick), found[0]))
    return parts, glass, through, report


def put_on(src, first, warp, generated, glasses, models, out):
    """Write the glasses into the character: a mesh of its own that hangs on the head bone alone"""
    d, b = load(src)
    parts, glass, through, report = build(first, warp, generated, glasses, models, lambda view, mask: highest(view, d, b, mask))
    a = d["meshes"][0]["primitives"][0]["attributes"]
    J, W = (np.concatenate([accessor(d, b, a[k]) for k in (kind + "_0", kind + "_1") if k in a], 1) for kind in ("JOINTS", "WEIGHTS"))
    bone = head_joint(accessor(d, b, a["POSITION"]), J.astype(int), W)
    w = Writer(d, b)
    # the picture: what the portraits show of each part, its edge carried on outwards
    tiles, corners = [], []
    for n, *_, mask in parts:
        rows, columns = np.flatnonzero(mask.any(1)), np.flatnonzero(mask.any(0))
        y0, y1, x0, x1 = rows[0] - 6, rows[-1] + 7, columns[0] - 6, columns[-1] + 7
        core = edt(mask) > min(2.0, 0.6 * edt(mask).max())
        i = edt(~core, return_distances=False, return_indices=True)
        tiles.append(glasses["portraits"][n][i[0], i[1]][max(y0, 0) : y1, max(x0, 0) : x1])
        corners.append((max(x0, 0), max(y0, 0)))
    wide, high = max(t.shape[1] for t in tiles), sum(t.shape[0] for t in tiles)
    picture = np.zeros((high, wide, 3), "u1")
    P, N, U, T, row, seen = [], [], [], [], 0, 0
    for (n, points, normals, faces, xy, _), tile, corner in zip(parts, tiles, corners):
        picture[row : row + tile.shape[0], : tile.shape[1]] = tile
        U.append((xy - corner + 0.5 + [0, row]) / [wide, high])
        P.append(points), N.append(normals), T.append(faces + seen)
        row, seen = row + tile.shape[0], seen + len(points)

    def prim(points, normals, faces, material, uv=None):
        joints, weights = np.zeros((len(points), 4), "u2"), np.zeros((len(points), 4), "f4")
        joints[:, 0], weights[:, 0] = bone, 1
        made = {"POSITION": w.accessor(points.astype("f4"), "VEC3", 34962, True), "NORMAL": w.accessor(normals.astype("f4"), "VEC3", 34962)}
        if uv is not None:
            made["TEXCOORD_0"] = w.accessor(uv.astype("f4"), "VEC2", 34962)
        made.update(JOINTS_0=w.accessor(joints, "VEC4", 34962), WEIGHTS_0=w.accessor(weights, "VEC4", 34962))
        d["materials"].append(material)
        return {"attributes": made, "indices": w.accessor(faces.astype("u4").ravel(), "SCALAR", 34963), "material": len(d["materials"]) - 1}

    texture = w.png(Image.fromarray(picture))
    prims = [prim(np.concatenate(P), np.concatenate(N), np.concatenate(T), {"name": "glasses_frame", "pbrMetallicRoughness": {"baseColorTexture": {"index": texture}, "metallicFactor": 0, "roughnessFactor": 0.35}}, np.concatenate(U))]
    if glass:
        light = float(through.mean())
        colour = np.clip((through - light) / max(1 - light, 0.05) * 0.5, 0, 1)
        look = {"baseColorFactor": [*map(float, colour), float(np.clip(1 - light, 0.05, 0.97))], "metallicFactor": 0, "roughnessFactor": 0.05}
        prims.append(prim(*glass[0], {"name": "glasses_lens", "alphaMode": "BLEND", "doubleSided": True, "pbrMetallicRoughness": look}))
        report["lens_lets_through"] = round(light, 2)
    host = next(i for i, x in enumerate(d["nodes"]) if x.get("mesh") == len(d["meshes"]) - 1)
    d["meshes"].append({"name": "glasses", "primitives": prims})
    d["nodes"].append({"name": "glasses", "mesh": len(d["meshes"]) - 1, "skin": d["nodes"][host]["skin"]})
    for scene in d["scenes"]:
        if host in scene["nodes"]:
            scene["nodes"].append(len(d["nodes"]) - 1)
    for x in d["nodes"]:
        if host in x.get("children", []):
            x["children"].append(len(d["nodes"]) - 1)
            break
    w.save(out)
    report["triangles"] = int(sum(len(t) for t in T))
    say("glasses", report)
    return report
