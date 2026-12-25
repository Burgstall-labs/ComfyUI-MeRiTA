"""Continue the photo from the new face onto the generated surface around it (hairline, forehead, neck), so that the border between the two textures disappears.

- a texel takes the photo where a photo view sees it, near the face border; the share fades with the distance;
- never across materials: photo and generated colour must be of the same kind (cloth, background and skin stay apart);
- ears are left alone. The tone is that of the generated surface, measured at the face border on a 2-4 cm scale."""

import cv2
import numpy as np
from scipy.spatial import cKDTree

from .raster import raster, tex
from .texels import Texels

sm = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))
unit = lambda x: x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)


def chroma(c):
    return c / np.maximum(c.sum(-1, keepdims=True), 0.05)


def tone(t, avg, skin_rgb):
    """tone correction t (factor per channel) is measured from skin: skin gets all of it, hair and other surfaces only its brightness"""
    s = (1 - sm((np.linalg.norm(chroma(avg) - chroma(skin_rgb), axis=1) - 0.07) / 0.06))[:, None]
    return t * s + (t @ np.array([0.3, 0.59, 0.11]))[:, None] * (1 - s)


def carry(points, colour, known, asked, more=None, step=0.002, fine=0.004, near=0.025, far=0.055, blot=2.5):
    """Skin that no portrait shows, between skin that they show: under the chin it would be a block of the generated colour. It takes the photographed colour around it, evened out
    the more the further away that is, and keeps its own grain, but no blot that stands out of it. known: how much of each point is photographed; asked: how much each point wants (0 to 1);
    more: (points, colours) of photographed skin on another surface, so that two surfaces that meet take the same colour. Fades out from `near` to `far` m"""
    good = np.flatnonzero(known > 0.6)
    want = np.flatnonzero(asked > 0.01)
    sources = [(points[good], colour[good])] + ([more] if more is not None else [])
    if sum(len(x) for x, _ in sources) < 200 or not len(want):
        return colour

    def cells(x, c, size):
        i = np.unique(np.floor(x / size).astype(int), axis=0, return_inverse=True)[1].ravel()
        n = np.bincount(i)
        mean = lambda a: np.stack([np.bincount(i, a[:, k]) / n for k in range(3)], 1)
        return mean(x), mean(c)

    gp, gc = cells(*(np.concatenate(a) for a in zip(*sources)), 2 * step)
    wp, wc = cells(points[want], colour[want], step)
    d, j = cKDTree(gp).query(wp, k=min(48, len(gp)), workers=6)
    s = np.maximum(fine, 0.7 * d[:, :1])
    w = np.exp(-0.5 * (d / s) ** 2)
    goal = (gc[j] * w[..., None]).sum(1) / w.sum(1)[:, None]
    e, i = cKDTree(wp).query(wp, k=min(24, len(wp)), workers=6)
    w = np.exp(-0.5 * (e / fine) ** 2)
    own = (wc[i] * w[..., None]).sum(1) / w.sum(1)[:, None]
    trust = 1 - sm((d[:, :1] - near) / (far - near))
    # from the cells back to the points, without steps
    e, i = cKDTree(wp).query(points[want], k=min(6, len(wp)), workers=6)
    w = 1 / np.maximum(e, 2e-4)
    back = lambda x: (x[i] * w[..., None]).sum(1) / w.sum(1)[:, None]
    grain = colour[want] - back(own)
    size = np.linalg.norm(grain, axis=1, keepdims=True)
    grain = grain * np.minimum(1, blot * np.median(size) / np.maximum(size, 1e-6))
    out = colour.copy()
    out[want] = np.clip(colour[want] + (back(goal) + grain - colour[want]) * back(trust) * asked[want][:, None], 0, 1)
    return out


def under_chin(off, border, below):
    """What touches the face from below is skin even when a bright shirt has coloured it; only something as different as hair is not. off: how far its colour is from that of the skin;
    border: m to the edge of the face; below: m below the chin"""
    return (1 - sm((off - 0.14) / 0.08)) * (1 - sm((border - 0.012) / 0.010)) * sm((below + 0.02) / 0.01)


def strand(gen, pho, skinlike):
    """0 to 1: where the photo shows a strand of dark hair, or its shadow, in front of what is skin on the surface. gen, pho: colours of both, averaged over a few millimetres.
    The hue of such a mixture is still near that of skin; it is the light that is missing"""
    return skinlike * sm((0.80 - (pho.sum(1) + 0.06) / (gen.sum(1) + 0.06)) / 0.12)


def stands_off(points, head, head_normals, above):
    """0 to 1: what stands off the head above the height `above` (the eyes), like the peak of a cap. No skin of the photo goes on it, although the photo shows the forehead there"""
    d, j = cKDTree(head).query(points, workers=6)
    height = ((points - head[j]) * head_normals[j]).sum(1)
    return sm((height - 0.005) / 0.004) * sm((points[:, 1] - above) / 0.01)


def background(img):
    """soft mask of the white studio background: near-white areas that reach the picture edge, a few pixels grown"""
    m = (img.min(2) > 0.88).astype("u1")
    lb = cv2.connectedComponents(m)[1]
    e = np.unique(np.r_[lb[0], lb[-1], lb[:, 0], lb[:, -1]])
    m = np.isin(lb, e[e > 0]).astype("u1")
    return cv2.GaussianBlur(cv2.dilate(m, np.ones((11, 11), "u1")).astype("f4"), (0, 0), 3)


def smooth_normals(v, n, f, r=0.010):
    # hair is made of small leaves: a 10 mm average says which way the head faces
    i = np.unique(f)
    g = np.round(v[i] / (r / 2)).astype(int)
    u, j = np.unique(g, axis=0, return_inverse=True)
    j = j.ravel()
    c = np.zeros((len(u), 3))
    q = np.zeros((len(u), 3))
    k = np.bincount(j)[:, None]
    np.add.at(c, j, v[i])
    np.add.at(q, j, n[i])
    c /= k
    q /= k
    o = np.zeros_like(v)
    t = cKDTree(c)
    d, a = t.query(v[i], k=24, workers=6)
    h = np.exp(-((d / (r * 0.6)) ** 2))
    o[i] = unit((q[a] * h[..., None]).sum(1))
    return o


def extend(IM, cv, cN, cuv, faces, bd, gw, Fp, ears, pview, pdir, psamp, PH, gains, gl, skin_rgb, border_P, border_lr, all_uv, chin, garment=None, more=None, head=None):
    """garment: vertices of cv that keep their texture. more: photographed points and colours of the face. head: (points, normals, height of the eyes) of the skin of the head. Returns new texture, per-texel weight map, and positions/weights of the changed texels"""
    H, W = IM.shape[:2]
    fs = faces[(bd[faces] < 0.10).all(1)]
    sN = smooth_normals(cv, cN, fs)
    uv = np.stack((cuv[..., 0] * W - 0.5, (1 - cuv[..., 1]) * H - 0.5), -1)
    fid, bb = raster(uv[fs], np.zeros((len(fs), 3)), W, H)
    k = fid >= 0
    q = fs[fid[k]]
    w = bb[k][..., None]
    del bb
    Q = (cv[q] * w).sum(1)
    N = unit((sN[q] * w).sum(1))
    dq = (bd[q] * w[..., 0]).sum(1)
    old = IM[k]
    C = np.zeros((len(Q), 3))
    Wt = np.zeros(len(Q))
    for n in ("front", "right", "left"):
        if n not in PH:
            continue
        xy, z = pview(n, Q)
        vz = N @ pdir(n)
        zb = np.full((1024, 1024), -9.0)
        for X, T in ((cv, fs), (gw, Fp)):
            gx, gz = pview(n, X)
            fd, fb = raster(gx[T], gz[T], 1024, 1024)
            m = fd >= 0
            zz = np.full((1024, 1024), -9.0)
            zz[m] = (gz[T[fd[m]]] * fb[m]).sum(1)
            zb = np.maximum(zb, zz)
        ix = np.clip(np.round(xy).astype(int), 0, 1023)
        inside = ((xy > 4) & (xy < 1019)).all(1)
        seen = (z > zb[ix[:, 1], ix[:, 0]] - 0.003) & inside
        back = background(PH[n])[ix[:, 1], ix[:, 0]]
        c = psamp(n, xy, PH)
        a = sm((vz - 0.30) / 0.35) * seen if n == "front" else sm((vz - 0.25) / 0.4) * seen * (1 - Wt)
        a = a * (1 - sm((back - 0.05) / 0.3))
        if n != "front":
            c = c * np.asarray(gains.get(n, [1, 1, 1]))
        C += c * a[:, None]
        Wt += a
    C /= np.maximum(Wt, 1e-6)[:, None]
    d, j = cKDTree(border_P).query(Q, k=8, workers=6)
    h = 1 / np.maximum(d, 1e-3)
    h /= h.sum(1, keepdims=True)
    s9 = np.flatnonzero(Wt > 0.3)[::9]
    av = C[s9][cKDTree(Q[s9]).query(Q[s9], k=40, workers=6)[1]].mean(1)[cKDTree(Q[s9]).query(Q, k=1, workers=6)[1]]
    C = np.clip(C * gl * tone(np.exp((border_lr[j] * h[..., None]).sum(1)), av * gl, skin_rgb), 0, 1)
    # spots that a hair strand hides from the photo take the photographed colour of their neighbours
    # (a small gap between strands counts as hidden too, or it would show as a lone patch)
    s5 = np.arange(0, len(Q), 5)
    dd, jj = cKDTree(Q[s5]).query(Q[s5], k=60, workers=6)
    al = ((N[s5][jj] * N[s5][:, None]).sum(-1) > 0.6) & (dd < 0.006)
    fr = ((Wt[s5][jj] > 0.5) * al).sum(1) / np.maximum(al.sum(1), 1)
    Wt = Wt * sm((fr[cKDTree(Q[s5]).query(Q, k=1, workers=6)[1]] - 0.45) / 0.2)
    good = np.flatnonzero(Wt > 0.6)[::3]
    hid = np.flatnonzero((Wt < 0.5) & (dq < 0.05))
    if len(good) > 1000 and len(hid):
        d, j = cKDTree(Q[good]).query(Q[hid], k=16, distance_upper_bound=0.008, workers=6)
        fin = np.isfinite(d)
        j = good[np.where(fin, j, 0)]
        h = np.where(fin, 1 / np.maximum(d, 3e-4) ** 2, 0) * ((N[j] * N[hid][:, None]).sum(-1) > 0.6)
        hs = h.sum(1)
        a = sm((0.008 - np.where(h > 0, d, 9).min(1)) / 0.004) * (hs > 0)
        b0 = Wt[hid]
        cn = (C[j] * h[..., None]).sum(1) / np.maximum(hs, 1e-9)[:, None]
        mw = (np.maximum(a - b0, 0) / np.maximum(np.maximum(a, b0), 1e-6))[:, None]
        C[hid] = C[hid] * (1 - mw) + cn * mw
        Wt[hid] = np.maximum(b0, a)
    # same kind of surface? compare colours averaged over about 4 mm, not single texels
    v = np.unique(fs)
    cc = tex(IM, cuv[v])
    t = cKDTree(cv[v])
    jj = t.query(Q, k=1, workers=6)[1]
    sel = np.unique(jj)
    nb = t.query(cv[v][sel], k=40, workers=6)[1]
    loc = np.zeros((len(v), 3))
    loc[sel] = np.median(cc[nb], 1)
    gen = loc[jj]
    # photo colour on the same scale
    tp = cKDTree(Q[::9])
    nq = tp.query(cv[v][sel], k=40, workers=6)[1]
    lp = np.zeros((len(v), 3))
    lp[sel] = np.median(C[::9][nq], 1)
    pho = lp[jj]
    kind = np.linalg.norm(chroma(gen) - chroma(pho), axis=1) + 0.10 * np.abs(np.log((gen.sum(1) + 0.06) / (pho.sum(1) + 0.06)))
    same = 1 - sm((kind - 0.13) / 0.08)
    off = np.linalg.norm(chroma(gen) - chroma(skin_rgb), axis=1) + 0.10 * np.abs(np.log((gen.sum(1) + 0.06) / (skin_rgb.sum() + 0.06)))
    skinlike = 1 - sm((off - 0.07) / 0.06)
    reach = (1 - sm((dq - 0.025) / 0.035)) * (1 - skinlike) + (1 - sm((dq - 0.060) / 0.035)) * skinlike
    ear = sm((cKDTree(ears).query(Q, workers=6)[0] - 0.004) / 0.008) if len(ears) else 1.0
    # right at the border hair may lie over skin in one of the two pictures: there only cloth is kept apart
    e = sm(Wt / 0.35) * reach * np.maximum(same, (1 - sm((dq - 0.006) / 0.012)) * (1 - sm((kind - 0.26) / 0.08))) * ear
    # small leftover islands of the old texture inside photographed skin or hair follow their surroundings (not cloth)
    s7 = np.arange(0, len(Q), 7)
    _, j = cKDTree(Q[s7]).query(Q, k=1, workers=6)
    dd, jj = cKDTree(Q[s7]).query(Q[s7], k=80, workers=6)
    al = ((N[s7][jj] * N[s7][:, None]).sum(-1) > 0.5) & (dd < 0.007) & (Wt[s7][jj] > 0.35)
    le = (e[s7][jj] * al).sum(1) / np.maximum(al.sum(1), 1)
    e = np.maximum(e, (sm((le[j] - 0.45) / 0.25) * sm(Wt / 0.35) * (kind < 0.30)))
    worn = 0.0 if garment is None else (garment[q] * w[..., 0]).sum(1)
    hides = strand(gen, pho, skinlike)
    if (hides[::3] > 0.3).any():  # and a few millimetres around it, where the photo is half hair
        hides = np.maximum(hides, skinlike * sm((0.007 - cKDTree(Q[::3][hides[::3] > 0.3]).query(Q, workers=6)[0]) / 0.004))
    peak = 0.0 if head is None else stands_off(Q, *head)
    if head is not None:
        shows_skin = np.linalg.norm(chroma(pho) - chroma(skin_rgb), axis=1) + 0.10 * np.abs(np.log((pho.sum(1) + 0.06) / (skin_rgb.sum() + 0.06)))
        e = e * (1 - peak * (1 - sm((shows_skin - 0.07) / 0.06)))
    e = e * (1 - worn) * (1 - hides)
    # fade out before the photo runs into cloth on the neck, instead of stopping at an edge
    stop = (Wt > 0.35) & (kind > 0.26) & (skinlike > 0.5) & (Q[:, 1] < chin) & (dq > 0.012)
    tl = cKDTree(Q[stop][::5]) if stop.sum() > 50 else None
    if tl is not None:
        e = e * np.where(dq > 0.012, sm((tl.query(Q, workers=6)[0] - 0.001) / 0.016), 1.0)
    m = np.zeros((H, W), "f4")
    m[k] = e
    soft = cv2.GaussianBlur(m, (0, 0), 3) / np.maximum(cv2.GaussianBlur(k.astype("f4"), (0, 0), 3), 1e-3)
    e = np.minimum(e, soft[k])
    out = IM.copy()
    new = old * (1 - e[:, None]) + C * e[:, None]
    # neck skin the photo does not reach: keep its light and detail, but move its hue to that of the photographed neck
    neck = (Q[:, 1] < chin) & (skinlike > 0.5)
    ref = neck & (e > 0.6)
    hue = 0.0
    if ref.sum() > 2000:
        tn = cKDTree(Q[neck][::7])
        on = new[neck][::7]
        pt = np.flatnonzero((Q[:, 1] < chin + 0.02) & (skinlike > 0.05))
        _, a = tn.query(Q[pt][::11], k=60, workers=6)
        low = on[a].mean(1)
        l2 = low[cKDTree(Q[pt][::11]).query(Q[pt], k=6, workers=6)[1]].mean(1)
        want = np.median(chroma(new[ref]), 0)
        g = np.clip(want / np.maximum(chroma(l2), 0.02), 0.75, 1.35)
        g /= (chroma(l2) * g).sum(1, keepdims=True)
        a = (0.85 * (skinlike * (1 - worn))[pt] * sm((chin + 0.02 - Q[pt][:, 1]) / 0.02))[:, None]
        hue = float(np.percentile(np.abs(g - 1).max(1), 95))
        new[pt] = np.clip(new[pt] * (1 + (g - 1) * a), 0, 1)
        m[k] = np.maximum(m[k], 0)
        mm = np.zeros((H, W), "f4")
        mm[k] = m[k]
        t2 = mm[k]
        t2[pt] = np.maximum(t2[pt], a[:, 0])
        mm[k] = t2
        m = mm
    asked = (1 - sm(e / 0.6)) * np.maximum(skinlike, under_chin(off, dq, chin - Q[:, 1])) * (1 - worn) * (1 - peak) * (1 - sm((dq - 0.06) / 0.035))
    new = carry(Q, new, e * (1 - worn), asked, more)
    shown = e * (1 - worn) > 0.6
    m[k] = np.maximum(m[k], asked)
    out[k] = new
    # carry the new colours over the island borders
    sheet = Texels(all_uv * [W, H], np.zeros(len(all_uv), bool), W, H)
    face = sheet.face.reshape(H, W)
    mine = np.zeros(len(all_uv) + 1, bool)
    mine[face[k]] = True
    mine[-1] = True  # texels nobody reads
    taken = ~mine[face]
    taken &= ~k
    f = k.astype("f4")
    for _ in range(3):
        g = cv2.GaussianBlur(f, (0, 0), 1.5)
        r = (f == 0) & ~taken & (g > 0.05) & (cv2.dilate((m > 0).astype("u1"), np.ones((9, 9), "u1")) > 0)
        if not r.any():
            break
        o2 = cv2.GaussianBlur(out * f[..., None], (0, 0), 1.5)
        out[r] = o2[r] / g[r][:, None]
        f[r] = 1
    leak = int((np.abs(out - IM).sum(2)[taken] > 0.02).sum())
    assert leak == 0, ("texels of other surfaces changed", leak)
    return (
        out,
        Q,
        e,
        (Q[shown], new[shown]),
        dict(extended_texels=int((e > 0.5).sum()), neck_hue_gain_p95=round(hue, 3), kind_median=round(float(np.median(kind[Wt > 0.35])), 3)),
    )
