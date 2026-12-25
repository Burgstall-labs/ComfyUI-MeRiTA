"""Natural colour for the parts of the lips a photo of a closed mouth cannot show.

The inner edge of the lips and the dark line at the mouth corners come from the shadow of the closed mouth, or from a flat filling. They stretch into grey
wedges and patches when the mouth opens. Here both are filled smoothly from the good lip and skin around them, the fine lines of the lip are continued by
mirroring, and only a thin soft crease stays in the corners. Texture only."""

import io

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

from . import say
from .glb_edit import Writer, image, load
from .raster import raster


BEARD = 0.06  # usual contrast of single hairs; 0.05 is stubble, 0.02 bare skin
sat = lambda x: (x.max(-1) - x.min(-1)) / np.maximum(x.max(-1), 0.02)


def roughness(light, on, px):
    """Contrast over 0.8 mm, where single hairs show. light: brightness; on: texels that count; px: mm per texel"""
    v = on.astype("f4")
    mean = lambda x: cv2.GaussianBlur((x * v).astype("f4"), (0, 0), 0.8 / px) / np.maximum(cv2.GaussianBlur(v, (0, 0), 0.8 / px), 1e-3)
    m = mean(light)
    return mean(np.abs(light - m) / np.maximum(m, 0.05))


def grows_beard(light, on, around, px):
    """Single hairs around the corners of the mouth: there dark is hair and no shadow. around: skin 3 to 12 mm from them -> (yes or no, contrast)"""
    rough = roughness(light, on, px)
    return bool(around.any() and rough[around].mean() > BEARD), rough


def mirrored(colour, good):
    """The picture carried on over the edge of its good part as its own mirror image"""
    j = distance_transform_edt(~good, return_distances=False, return_indices=True)
    y, x = [np.clip(2 * j[a] - i, 0, good.shape[a] - 1) for a, i in enumerate(np.indices(good.shape))]
    return colour[j[0][y, x], j[1][y, x]]  # from there the nearest good place


def colour_lips(src, folder, out):
    d, b = load(src)
    mt = next(m for m in d["materials"] if m.get("name") == "gnm_face")
    im = d["textures"][mt["pbrMetallicRoughness"]["baseColorTexture"]["index"]]["source"]
    B = paint(np.asarray(image(d, b, im).convert("RGB")).astype("f4") / 255, np.load(folder + "/face.npz"), np.load(folder + "/groups.npz"))
    w = Writer(d, b)
    fo = io.BytesIO()
    Image.fromarray((B * 255 + 0.5).astype("u1")).save(fo, "PNG")
    d["images"][im] = {"mimeType": "image/png", "bufferView": w.view(fo.getvalue())}
    w.save(out)


def paint(B, z, G):
    """B: picture of the face, 0 to 1; z, G: face.npz and groups.npz -> the picture with new lips and corners"""
    gw, F, Fp, tu, s = z["gw"], z["F"], z["Fp"], z["tu"].astype(float), float(z["s"])
    sm = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))
    R = B.shape[0]
    lum = lambda x: x @ np.array([0.2126, 0.7152, 0.0722], "f4")
    lipv = (G["upper_lip"] | G["lower_lip"]) & G["skin_exterior"]
    e = np.unique(np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1), axis=0)
    nb = np.zeros(len(gw), bool)
    nb[e[lipv[e[:, 0]], 1]] = True
    nb[e[lipv[e[:, 1]], 0]] = True
    edge = np.flatnonzero(G["mouth_sock"] & nb)
    # window of the texture around the lips, position of every texel on the face, distance to the inner edge
    near = cKDTree(gw[lipv]).query(gw)[0] < 0.012 * s
    use = near[Fp].all(1) & G["skin_exterior"][Fp].all(1)
    T = tu[use] * R - 0.5
    fid, bc = raster(T, np.zeros((len(T), 3)), R, R)
    k = fid >= 0
    y0, y1 = np.flatnonzero(k.any(1))[[0, -1]]
    x0, x1 = np.flatnonzero(k.any(0))[[0, -1]]
    w_ = (slice(max(y0 - 8, 0), y1 + 9), slice(max(x0 - 8, 0), x1 + 9))
    k = k[w_]
    f = Fp[use][fid[w_][k]]
    q = bc[w_][k]
    P = (gw[f] * q[..., None]).sum(1)
    C = B[w_].copy()
    lip = np.zeros(k.shape, "f4")
    lip[k] = (lipv[f] * q).sum(1)
    le = np.full(k.shape, 1e3)
    le[k] = cKDTree(gw[edge]).query(P, workers=8)[0] * 1000 / s
    lv = np.flatnonzero(lipv)
    cn = [gw[lv[gw[lv, 0].argmin()]], gw[lv[gw[lv, 0].argmax()]]]
    cd_ = np.full(k.shape, 1e3)
    cd_[k] = np.min([np.linalg.norm(P - c, axis=1) for c in cn], 0) * 1000 / s  # all in template mm
    IN, MAX, CR = 3.0, 6.0, 7.5
    corner = k & (cd_ < CR)
    core = k & (lip > 0.5) & (le < IN)
    # the shadow line of the closed mouth lies just outside the inner part: a thin valley, darker than the lip on both sides of it. Only that line is taken along, the lip around it stays
    g0 = lum(C)
    hat = cv2.morphologyEx(g0, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))) - g0
    line = k & (lip > 0.5) & (le < MAX) & (hat > 0.10 * np.maximum(g0, 0.12) + 0.012)
    ul = np.zeros(k.shape)
    ul[k] = (G["upper_lip"][f] * q).sum(1)
    red = (C[..., 0] - C[..., 1]) / np.maximum(C[..., 0], 0.05)
    for on in (ul > 0.5, ul <= 0.5):
        m = k & (lip > 0.5) & on & (le > 3.3) & (le < 5.5) & (cd_ > 5)
        line |= (
            k
            & (lip > 0.5)
            & on
            & (cd_ > 3)
            & (((le < 4) & (red < 0.6 * np.percentile(red[m], 70))) | ((le < MAX) & (g0 < 0.55 * np.percentile(g0[m], 70))))
        )  # and what is grey or nearly black there
    line = cv2.dilate(line.astype("u1"), np.ones((3, 3), "u1")) > 0
    line &= k & (lip > 0.5) & (le < MAX)
    n_, lab = cv2.connectedComponents((core | line).astype("u1"))
    inner = (core | line) & np.isin(lab, np.unique(lab[core]))

    def fill(hole, on=None):  # smooth surface through the border of the hole (heat flow, coarse to fine), fed only from `on`
        on = k if on is None else on
        hole = hole & on
        y = C.copy()
        g = (on & ~hole).astype("f4")
        v = on.astype("f4")
        n = cv2.GaussianBlur(C * g[..., None], (0, 0), 12) / np.maximum(cv2.GaussianBlur(g, (0, 0), 12), 1e-4)[..., None]
        y[hole] = n[hole]
        for sg, it in ((5, 60), (2.5, 80), (1.2, 120)):
            w2 = np.maximum(cv2.GaussianBlur(v, (0, 0), sg), 1e-4)[..., None]
            for _ in range(it):
                b_ = cv2.GaussianBlur(y * v[..., None], (0, 0), sg) / w2
                y[hole] = b_[hole]
        return y

    # dark or grey texels in the corners: darker than the smooth surface laid over the corner from outside
    S0 = fill(inner | corner)
    L, L0 = lum(C), lum(S0)
    dark = corner & ((L < 0.86 * L0) | (sat(C) < 0.72 * sat(S0)))
    dark = cv2.morphologyEx(dark.astype("u1"), cv2.MORPH_OPEN, np.ones((3, 3), "u1"))
    dark = cv2.dilate(dark, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0
    Pf = np.zeros((*k.shape, 3))
    Pf[k] = P
    px = float(np.median(np.linalg.norm(np.diff(Pf, axis=1), axis=2)[k[:, 1:] & k[:, :-1]]) * 1000 / s)
    # where a beard grows, dark and grey is hair and stays; only what is flat there was shown by no portrait
    around = k & (lip < 0.2) & (cd_ > 3) & (cd_ < 12)
    beard, rough = grows_beard(L, k, around, px)
    grey = np.zeros(k.shape, bool)
    if beard:
        flat = k & (cd_ < 12) & (rough < 0.45 * np.median(rough[around])) & (sat(C) < 0.25)
        flat = cv2.morphologyEx(flat.astype("u1"), cv2.MORPH_OPEN, np.ones((3, 3), "u1"))
        size = 2 * int(round(1.0 / px)) + 1
        dark = (cv2.dilate(flat, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))) > 0) & k
        mid = k & (lip > 0.8) & (le > IN) & (cd_ > 5)
        grey = k & (lip > 0.5) & (sat(C) < 0.6 * np.median(sat(C)[mid])) if mid.any() else grey
    hole = (inner | dark) & k
    # the lip is filled from the lip, the skin from the skin; the two meet softly at the edge of the lip
    S1 = fill(hole)
    lw = (sm((cv2.GaussianBlur(lip, (0, 0), 2.5) - 0.35) / 0.45) * (1 if beard else sm((cd_ - 0.8) / 5)))[..., None]
    if beard:
        S1 = np.where((hole & (lip < 0.5) | (lw[..., 0] < 1) & hole)[..., None], mirrored(C, k & ~hole & (lip < 0.5)), S1)
    for on in (k & (lip > 0.5) & (ul > 0.5), k & (lip > 0.5) & (ul <= 0.5)):
        y = fill(hole, on & (hole | ~grey))
        m = hole & on
        S1[m] = (S1 * (1 - lw) + y * lw)[m]
    # fine lines of the lip, mirrored at the edge of the filled part
    hp = C - cv2.GaussianBlur(C, (0, 0), 2.5)
    good = k & (lip > 0.5) & (le > IN + 0.3) & (le < IN * 2 + 0.6) & ~cv2.dilate(hole.astype("u1"), np.ones((5, 5), "u1")).astype(bool)
    up = np.zeros(k.shape)
    up[k] = (G["upper_lip"][f] * q).sum(1)
    key = lambda m: np.c_[Pf[m][:, 0] * 1000 / s, le[m], (up[m] > 0.5) * 50.0]
    dst = hole & (lip > 0.5)
    kd = key(dst)
    kd[:, 1] = 2 * IN + 0.3 - kd[:, 1]
    j = cKDTree(key(good)).query(kd)[1]
    S1[dst] += 0.6 * hp[good][j]
    # the crease that stays: one thin line, from where the lips part, through the corner of the mouth, and a little further the way the dark part of the photo goes; fades out
    cr = np.zeros(k.shape, "f4")
    yy, xx = np.mgrid[: k.shape[0], : k.shape[1]]
    dk0 = dark & (L < 0.86 * L0)
    VT = np.full((len(gw), 2), np.nan)
    VT[Fp[use].ravel()] = (tu[use] * R - 0.5).reshape(-1, 2)
    VT -= [w_[1].start, w_[0].start]
    u_, l_ = G["upper_lip"] & G["skin_exterior"], G["lower_lip"] & G["skin_exterior"]
    eb = e[(u_[e[:, 0]] & l_[e[:, 1]]) | (l_[e[:, 0]] & u_[e[:, 1]])]
    VB = VT[eb].mean(1)
    VB = VB[np.isfinite(VB).all(1)]
    cx = np.nanmedian(VT[lv, 0])
    for sg in (-1, 1):
        c_ = VB[(VB[:, 0] - cx) * sg > 0]
        c_ = c_[np.argsort(c_[:, 0] * sg)]
        e_ = c_[-1]
        m = dk0 & ((xx - e_[0]) * sg > 2)
        dx, dy = (xx[m] - e_[0]) * sg, yy[m] - e_[1]
        sl = float(np.clip((dx * dy).sum() / max((dx * dx).sum(), 1e-6), -0.5, 0.5)) if m.sum() > 20 else 0.0
        ln_ = min(float(np.percentile(dx, 90)) if m.sum() > 20 else 0, 3.5 / px)
        g = np.linspace(0, 1, 40)
        o_ = np.c_[e_[0] + sg * g * ln_, e_[1] + sl * g * ln_]
        pl = np.concatenate([c_, o_[1:]])
        sm_ = lambda v: np.convolve(np.pad(v, 4, "edge"), np.ones(9) / 9, "valid")
        q_ = np.linspace(0, 1, 120)
        al = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pl, axis=0), axis=1))]
        al /= al[-1]
        pl = np.c_[sm_(np.interp(q_, al, pl[:, 0])), sm_(np.interp(q_, al, pl[:, 1]))]
        en = sm(q_ / 0.25) * sm((1 - q_) / 0.45)
        dd, ii = cKDTree(pl).query(np.c_[xx[k], yy[k]])
        cr[k] = np.maximum(cr[k], np.exp(-((dd * px / 0.7) ** 2)) * en[ii])
    S1 *= 1 - cr[..., None] * np.array([0.20, 0.28, 0.30], "f4")
    a = cv2.GaussianBlur(hole.astype("f4"), (0, 0), 1.6)
    a = np.maximum(np.maximum(a, cv2.erode(hole.astype("u1"), np.ones((3, 3), "u1"))), cr) * k
    O = C * (1 - a[..., None]) + S1 * a[..., None]
    B[w_] = np.where(k[..., None], np.clip(O, 0, 1), C)
    # carry the new colour over the UV border
    kk = k.astype("f4")
    g_ = cv2.GaussianBlur(kk, (0, 0), 2)
    bl = cv2.GaussianBlur(B[w_] * kk[..., None], (0, 0), 2)
    m = (kk == 0) & (g_ > 0.05) & (cv2.dilate(hole.astype("u1"), np.ones((9, 9), "u1")) > 0)
    v = B[w_]
    v[m] = bl[m] / g_[m][:, None]
    B[w_] = v
    say("texel mm", round(px, 3), "filled inner", int(inner.sum()), "corner", int((dark & ~inner).sum()))
    return B
