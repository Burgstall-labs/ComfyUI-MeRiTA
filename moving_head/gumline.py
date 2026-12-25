"""Gum line of every tooth as a smooth scallop, and the tooth and gum texture baked from it."""

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .raster import raster

JAWS = (("upper_teeth_and_gums", 1), ("lower_teeth_and_gums", -1))
GUM = 0.002  # m of gum above the central upper teeth that a raised lip shows at most, in the size of the head model
LIP = 0.001  # m between the teeth and the skin of a lip that is stretched over them
LIP_NEAR = 0.0025  # m: a tooth this near, seen from the front, is under the skin
LIP_FADE = 0.012  # m from the lips: half as far the skin comes with them, and half as far again it gives way
LIP_ACROSS = 6.0  # mm: so far to the side a lip comes along
LIP_MIDDLE, LIP_SIDE = 0.014, 0.027  # m from the middle: the lip comes down as a whole up to the first, not at all from the second on (the corners of the mouth)


def cover(moves, points, groups, gum, R, size):
    """The upper lip of the clip belongs to another mouth: it rises as far as the teeth of that person are long. Over shorter teeth the same lip bares a band
    of gum that the clip never shows. Such a lip comes down until it shows GUM of gum; the skin between it and the nose gives way evenly.
    moves: (T, N, 3) of every frame; points: (N, 3) at rest; groups: upper_lip, lower_lip, mouth_sock, skin_exterior, nose_region (N, bool);
    gum: (3) a point on the gum line of the central upper teeth; R, size: from the frame of the head model to that of the character
    -> moves, how far the lip came down (T, m)"""
    X, D, line = points @ R / size, moves @ R / size, (gum @ R / size)[1]
    sm = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))
    lip = np.flatnonzero(groups["upper_lip"] & ~groups["mouth_sock"])
    middle = X[lip, 0].mean()
    edge = lip[np.abs(X[lip, 0] - middle) < 0.007]
    column = np.round((X[edge, 0] - middle) / 0.002).astype(int)  # the edge is the lowest point of the lip in every 2 mm of its width
    bared = np.maximum(np.mean([(X[e, 1] + D[:, e, 1]).min(1) for e in (edge[column == c] for c in np.unique(column))], 0) - line - GUM, 0)
    if not bared.any():
        return moves, bared * size
    # 1 on the edge of the lip, 0 at the nose and at the corners of the mouth; behind the edge, inside the mouth, it fades over 6 mm
    low = X[edge, 1].min()
    nose = np.flatnonzero(groups["nose_region"] & groups["skin_exterior"] & (np.abs(X[:, 0] - middle) < 0.007))
    top = X[nose, 1].min() if len(nose) else low + 0.02
    skin = groups["skin_exterior"] & ~groups["lower_lip"] & (groups["upper_lip"] | (X[:, 1] > low))
    share = np.where(skin, sm((top - X[:, 1]) / max(top - low, 1e-4)), 0.0)
    inside = np.flatnonzero(groups["mouth_sock"] & ~groups["skin_exterior"])
    if len(inside):
        far, k = cKDTree(X[lip]).query(X[inside])
        nearer = far < cKDTree(X[groups["lower_lip"]]).query(X[inside])[0] if groups["lower_lip"].any() else True
        share[inside] = share[lip[k]] * (1 - sm(far / 0.006)) * nearer
    share *= 1 - sm((np.abs(X[:, 0] - middle) - LIP_MIDDLE) / (LIP_SIDE - LIP_MIDDLE))
    down = -bared[:, None, None] * share[None, :, None] * np.array([0, 1.0, 0])
    return moves + (down @ R.T * size).astype(moves.dtype), bared * size


def on_teeth(moves, points, groups, size):
    """A lip lies on the teeth. The clip does not show how far back a lip is: followed alone, a lip that is stretched or raised goes into the teeth,
    and teeth that are pushed back behind such a lip stand deep in the mouth in every other frame. Here the lip comes forward instead, as far as the teeth
    under it need. It comes as a band that lies along the teeth, evenly from side to side and over the frames, and the skin around gives way.
    moves: (T, N, 3) of every frame; points: (N, 3) at rest, z forward; groups: upper_lip, lower_lip, skin_exterior, upper_teeth_and_gums,
    lower_teeth_and_gums (N, bool); size: of the character against the head model -> moves"""
    teeth = np.flatnonzero(groups["upper_teeth_and_gums"] | groups["lower_teeth_and_gums"])
    both = groups["upper_lip"] | groups["lower_lip"]
    if not len(teeth) or not both.any():
        return moves
    ease = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))
    far = [cKDTree(points[groups[k]]).query(points)[0] / size if groups[k].any() else np.full(len(points), np.inf) for k in ("upper_lip", "lower_lip")]
    body = np.flatnonzero((groups["skin_exterior"] | both) & (np.minimum(*far) < 1.5 * LIP_FADE))
    near, upper = np.minimum(*far)[body], (far[0] <= far[1])[body]
    give = ease(1.5 - near / LIP_FADE)  # the lips and a little more of the skin come as a whole
    skin = np.flatnonzero(groups["skin_exterior"][body] & (near < LIP_FADE))
    across = points[body, 0] / size
    column = np.round(across * 1000).astype(int)
    column -= column.min()
    corner = np.abs(across - across[near == 0].mean())  # where the lips meet they come together
    corner = 1 - ease((corner[near == 0].max() - corner) / 0.006)
    need = np.zeros((len(moves), 2, column.max() + 1))
    for t, move in enumerate(moves):
        now = points + move
        d, k = cKDTree(now[teeth][:, :2]).query(now[body[skin]][:, :2], k=min(8, len(teeth)), distance_upper_bound=LIP_NEAR * size)
        front = np.where(np.isfinite(d), now[teeth][np.minimum(k, len(teeth) - 1), 2], -np.inf).max(1)
        miss = np.maximum(front + LIP * size - now[body[skin], 2], 0) / give[skin]
        for lip, own in enumerate((upper[skin], ~upper[skin])):
            np.maximum.at(need[t, lip], column[skin[own]], miss[own])
    if not need.any():
        return moves
    need = gaussian_filter1d(maximum_filter1d(need, 3, axis=0, mode="nearest"), 1.0, axis=0, mode="nearest", radius=1)
    apart = np.maximum(np.abs(np.arange(need.shape[2]) - (across - across.min())[:, None] * 1000) - 1, 0)
    spread = np.exp(-0.5 * (apart / LIP_ACROSS) ** 2)
    for t in np.flatnonzero(need.any((1, 2))):
        lips = np.stack([(need[t, lip] * spread).max(1) for lip in range(2)])
        own = np.where(upper, lips[0], lips[1])
        moves[t, body, 2] += (own + (lips.max(0) - own) * corner) * give
    return moves


def line(t, x):
    """gum height at local coordinates x: a flat arch across the tooth, front and back side fitted separately"""
    u = np.clip((x @ t["a"]) / t["hw"], -1.05, 1.05)
    f = np.clip((x @ t["r"] - t["m0"]) / 0.0012 * 0.5 + 0.5, 0, 1)
    ar = lambda co: co[0] + co[1] * u - co[2] * np.abs(u) ** 2.4
    return ar(t["co"][0]) * f + ar(t["co"][1]) * (1 - f)


def even(teeth, sg):
    """No upper tooth shows more crown than the two central ones: a longer canine looks like a fang. The gum line of such a tooth comes down as a whole"""
    height = lambda t: sg * (t["co"][0][0] - t["tip"])
    middle = np.mean([t["c"][0] for t in teeth])
    limit = np.mean([height(t) for t in sorted(teeth, key=lambda t: abs(t["c"][0] - middle))[:2]])
    for t in teeth:
        over = max(height(t) - limit, 0)
        t["co"] = [side - np.array([sg * over, 0, 0]) for side in t["co"]]


def fit(v, F, G, tv):
    """per jaw: tooth label of each vertex, tooth frames and the ring height y(angle around the tooth).
    tv: neutral GNM vertices; which gum points are on the front of a tooth is decided there, so it does not depend on how a head is tilted"""
    out = []
    n = len(v)
    for q, sg in JAWS:
        U = G[q]
        T = U & G["teeth"]
        ff = F[T[F].all(1)]
        l = connected_components(
            coo_matrix((np.ones(2 * len(ff)), (np.r_[ff[:, 0], ff[:, 1]], np.r_[ff[:, 1], ff[:, 2]])), shape=(n, n)), directed=False
        )[1]
        ids = np.unique(l[T])
        c = np.array([v[l == k].mean(0) for k in ids])
        mid = np.array([c[:, 0].mean(), 0, c[:, 2].min() + 0.35 * np.ptp(c[:, 2])])
        J = dict(q=q, sg=sg, teeth=[], pts=[], lab=[])
        for i, k in enumerate(ids):
            w = np.flatnonzero(l == k)
            ring = w[G["gums"][w]]
            r = (c[i] - mid) * [1, 0, 1]
            r /= np.linalg.norm(r)
            a = np.array([r[2], 0, -r[0]])
            x = v[ring] - c[i]
            hw = np.ptp((v[w] - c[i]) @ a) / 2
            u = (x @ a) / hw
            co = []
            xr = x @ r
            tc = np.array([tv[l == j].mean(0) for j in ids])
            tm = np.array([tc[:, 0].mean(), 0, tc[:, 2].min() + 0.35 * np.ptp(tc[:, 2])])
            tr = (tc[i] - tm) * [1, 0, 1]
            tr /= np.linalg.norm(tr)
            fs = (tv[ring] - tc[i]) @ tr > 0
            assert min(fs.sum(), (~fs).sum()) > 3, "a tooth has no front or back gum points"
            m0 = (np.percentile(xr[fs], 10) + np.percentile(xr[~fs], 90)) / 2
            for side in (fs, ~fs):
                A = np.stack([np.ones(side.sum()), u[side], -np.abs(u[side]) ** 2.4], 1)
                q0 = np.linalg.solve(A.T @ A + np.diag([1e-6, 0.3, 0.02]), A.T @ (v[ring][side][:, 1] - v[ring][side][:, 1].mean()))
                q0[0] += v[ring][side][:, 1].mean()
                q0[2] = sg * np.clip(sg * q0[2], 0.0006, 0.0030)
                co.append(q0)
            tip = (v[w][:, 1] * sg).min() * sg
            J["teeth"].append(dict(c=c[i], r=r, a=a, m0=m0, hw=hw, co=co, tip=tip, width=np.ptp((v[w] - c[i]) @ a)))
            e = w[~G["gums"][w]]
            J["pts"].append(v[e])
            J["lab"].append(np.full(len(e), i))
        if sg > 0:
            even(J["teeth"], sg)
        J["pts"] = np.concatenate(J["pts"])
        J["lab"] = np.concatenate(J["lab"])
        out.append(J)
    return out


def push_back(points, need, width=np.radians(30)):
    """how far (m) each point of one jaw goes back so that every point goes at least as far as it needs to. The same over the whole height of
    a tooth and nearly the same for its neighbours: pushing back only the touched points bends single teeth"""
    if need.max() <= 0:
        return np.zeros(len(points))
    middle = (points[:, 0].min() + points[:, 0].max()) / 2, points[:, 2].min() + 0.35 * np.ptp(points[:, 2])
    angle = np.arctan2(points[:, 0] - middle[0], points[:, 2] - middle[1])
    touched = np.flatnonzero(need > 0)
    column = np.round(angle[touched] / np.radians(1)).astype(int)
    columns = np.unique(column)
    most = np.array([need[touched[column == c]].max() for c in columns])
    apart = (angle[:, None] - np.radians(columns)[None] + np.pi) % (2 * np.pi) - np.pi
    return np.maximum((most * np.exp(-0.5 * (np.maximum(np.abs(apart) - np.radians(0.6), 0) / width) ** 2)).max(1), 0)


def crown(J):
    """height and width of the two central teeth, seen from the front"""
    k = np.argsort([abs(t["c"][0] - np.mean([q["c"][0] for q in J["teeth"]])) for t in J["teeth"]])[:2]
    return (
        float(np.mean([abs((J["teeth"][i]["co"][0][0]) - J["teeth"][i]["tip"]) for i in k])),
        float(np.mean([J["teeth"][i]["width"] for i in k])),
        float(np.mean([J["teeth"][i]["co"][0][0] for i in k])),
    )


def visible(v, F, G, J):
    """gum line and tip of the two central teeth as they are seen from the front"""
    f = F[G[J["q"]][F].all(1)]
    S = 12000.0
    o = v[f][:, :, :2].reshape(-1, 2).min(0)
    p = (v[f][:, :, :2] - o) * S
    w, h = np.ceil(p.reshape(-1, 2).max(0)).astype(int) + 2
    fid, b = raster(p, v[f][:, :, 2], int(w), int(h))
    k = fid >= 0
    q = f[fid[k]]
    d = field(J, (v[q] * b[k][..., None]).sum(1))
    gum = ~G["teeth"][q].any(1)
    d = np.where(gum, -1.0, np.where(~G["gums"][q].any(1), 1.0, d))
    m = np.zeros(k.shape, bool)
    m[k] = d > 0
    top, tip = [], []
    mid = np.mean([t["c"][0] for t in J["teeth"]])
    for i in np.argsort([abs(t["c"][0] - mid) for t in J["teeth"]])[:2]:
        for x in range(int((J["teeth"][i]["c"][0] - 0.0015 - o[0]) * S), int((J["teeth"][i]["c"][0] + 0.0015 - o[0]) * S)):
            r = np.flatnonzero(m[:, x])
            if len(r) > 20:
                top.append(r.max() if J["sg"] > 0 else r.min())
                tip.append(r.min() if J["sg"] > 0 else r.max())
    return np.median(top) / S + o[1], np.median(tip) / S + o[1]


def field(J, P):
    """>0 on the tooth, <0 on the gum, in metres"""
    lab = J["lab"][cKDTree(J["pts"]).query(P, workers=8)[1]]
    o = np.zeros(len(P))
    for i, t in enumerate(J["teeth"]):
        k = lab == i
        x = P[k] - t["c"]
        o[k] = J["sg"] * (line(t, x) - P[k][:, 1])
    return o


def bake(v, F, G, tv, uv, path, R=2048):
    """texture 2R x R (upper jaw left, lower jaw right); returns faces and their UVs"""
    im = np.zeros((R, 2 * R, 3), "f4")
    Fs, Us = [], []
    sm = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))
    for h, J in enumerate(fit(v, F, G, tv)):
        s = G[J["q"]][F].all(1)
        f = F[s]
        u = uv[s].astype("f8") % 1.0
        u[..., 1] = 1 - u[..., 1]
        fid, b = raster(u * R - 0.5, np.zeros((len(f), 3)), R, R)
        k = fid >= 0
        q = f[fid[k]]
        P = (v[q] * b[k][..., None]).sum(1)
        d = field(J, P)
        gum = ~G["teeth"][q].any(1)
        d = np.where(gum, np.minimum(d, -0.0004), d)
        d = np.where(~G["gums"][q].any(1), np.maximum(d, 0.0006), d)
        w = sm(d / 0.00024 + 0.5)[:, None]
        rng = np.random.default_rng(3)
        nz = cv2.GaussianBlur(rng.normal(size=(R, R)).astype("f4"), (0, 0), 9)
        nz = (nz / nz.std())[k][:, None]
        g = np.array([0.47, 0.165, 0.15]) * (1 - 0.25 * np.exp(-((np.minimum(d, 0) / 0.0004) ** 2)))[:, None] * (1 + 0.04 * nz)
        t = (
            np.array([0.80, 0.74, 0.62])
            * (1 - 0.16 * np.exp(-np.maximum(d, 0) / 0.0016))[:, None]
            * np.where(True, [1, 0.985, 0.955], 1) ** np.exp(-np.maximum(d, 0) / 0.003)[:, None]
        )
        c = g * (1 - w) + t * w
        a = np.zeros((R, R, 3), "f4")
        a[k] = c
        m = k.astype("f4")
        # bleed the colour past the UV islands
        for _ in range(3):
            bl = cv2.GaussianBlur(a, (0, 0), 3) / np.maximum(cv2.GaussianBlur(m, (0, 0), 3), 1e-4)[..., None]
            nw = (m == 0) & (cv2.GaussianBlur(m, (0, 0), 3) > 0.02)
            a[nw] = bl[nw]
            m[nw] = 1
        a[m == 0] = [0.4, 0.15, 0.14]
        im[:, h * R : (h + 1) * R] = a
        u2 = np.stack(((u[..., 0] + h) / 2, 1 - u[..., 1]), -1)
        Fs.append(f)
        Us.append(u2)
    assert np.isfinite(im).all(), "tooth texture has empty values"
    im = np.where(im <= 0.0031308, im * 12.92, 1.055 * np.maximum(im, 1e-6) ** (1 / 2.4) - 0.055)
    Image.fromarray((im.clip(0, 1) * 255).round().astype("u1")).save(path)
    return np.concatenate(Fs), np.concatenate(Us)
