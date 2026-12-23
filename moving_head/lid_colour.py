"""Take the painted upper lashes of the photo off the skin of the upper lid.

The skin that covers the eye when it closes is a thin band when the eye is open, so lashes painted there stretch into dark streaks at every blink. In that band
only, thin dark streaks across the lid are filled from the skin beside them; the dark line of the lashes stays at the very edge of the lid. Colour only.
"""

import io

import cv2
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from . import say
from . import gnm
from .glb_edit import Writer, image, load
from .raster import raster


def colour_lids(src, folder, models, out):
    z = np.load(folder + "/face.npz")
    G = np.load(folder + "/groups.npz")
    gw, F, Fp, tu, s = z["gw"].astype(float), z["F"], z["Fp"], z["tu"].astype(float), float(z["s"])
    sm = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))
    mm = 1000 / s
    ox = gnm.shape(models, gnm.SHAPE_OPENXR)
    oz = lambda e: ox(None, e)
    eb = np.array([float(n.startswith("eyes_closed")) for n in ox.expression_names])
    BL = s * (oz(eb) - oz(eb * 0)) @ z["R"].T
    d, b = load(src)
    mt = next(m for m in d["materials"] if m.get("name") == "gnm_face")
    im = d["textures"][mt["pbrMetallicRoughness"]["baseColorTexture"]["index"]]["source"]
    B = np.asarray(image(d, b, im).convert("RGB")).astype("f4") / 255
    R = B.shape[0]
    ex = G["skin_exterior"]
    e = np.unique(np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1), axis=0)
    nb = np.zeros(len(gw), bool)
    so = G["eye_sockets"]
    nb[e[so[e[:, 0]], 1]] = True
    nb[e[so[e[:, 1]], 0]] = True
    st = lambda v: np.linalg.norm(np.cross(v[Fp[:, 1]] - v[Fp[:, 0]], v[Fp[:, 2]] - v[Fp[:, 0]]), axis=1)
    ratio = st(gw + BL) / np.maximum(st(gw), 1e-12)
    rep = []
    for eye in ("left_eye", "right_eye"):
        c = gw[G[eye]].mean(0)
        near = np.linalg.norm(gw - c, axis=1) * mm < 26
        rim = np.flatnonzero(nb & ex & near & (np.linalg.norm(BL, axis=1) * mm > 4))
        use = near[Fp].all(1) & ex[Fp].all(1)
        T = tu[use] * R - 0.5
        fid, bc = raster(T, np.zeros((len(T), 3)), R, R)
        k = fid >= 0
        y0, y1 = np.flatnonzero(k.any(1))[[0, -1]]
        x0, x1 = np.flatnonzero(k.any(0))[[0, -1]]
        w = (slice(y0, y1 + 1), slice(x0, x1 + 1))
        k = k[w]
        fi = fid[w][k]
        f = Fp[use][fi]
        q = bc[w][k]
        P = (gw[f] * q[..., None]).sum(1)
        C = B[w].copy()
        va = np.zeros(len(gw))
        cn = np.zeros(len(gw))
        [(np.add.at(va, Fp[use][:, j], np.log(np.clip(ratio[use], 0.2, 20))), np.add.at(cn, Fp[use][:, j], 1)) for j in range(3)]
        va = np.exp(va / np.maximum(cn, 1))
        sr = np.zeros(k.shape, "f4")
        sr[k] = (va[f] * q).sum(1)
        bl = np.zeros(k.shape, "f4")
        bl[k] = (np.linalg.norm(BL, axis=1)[f] * q).sum(1) * mm
        dr = np.full(k.shape, 1e3, "f4")
        re = e[np.isin(e[:, 0], rim) & np.isin(e[:, 1], rim)]
        ln = np.concatenate([gw[re[:, 0]] * (1 - x) + gw[re[:, 1]] * x for x in np.linspace(0, 1, 9)])
        dr[k] = cKDTree(ln).query(P, workers=8)[0] * mm
        a = sm((sr - 1.25) / 0.6) * sm((bl - 1.0) / 2.0) * sm((dr - 0.25) / 0.35) * sm((4.6 - dr) / 1.6) * k
        a = cv2.GaussianBlur(a.astype("f4"), (0, 0), 1.0) * (dr > 0.15) * k  # where the skin stretches when the eye closes, except the very edge
        Pf = np.zeros((*k.shape, 3))
        Pf[k] = P
        px = float(np.median(np.linalg.norm(np.diff(Pf, axis=1), axis=2)[k[:, 1:] & k[:, :-1]]) * mm)
        n = int(round(2.6 / px)) | 1
        v = k.astype("f4")
        g = cv2.GaussianBlur(v, (0, 0), 4)
        X = C.copy()
        fl = cv2.GaussianBlur(C * v[..., None], (0, 0), 4) / np.maximum(g, 1e-3)[..., None]
        X[~k] = fl[~k]
        Y = cv2.morphologyEx(X, cv2.MORPH_CLOSE, np.ones((1, n), "u1"))
        Y2 = cv2.GaussianBlur(cv2.morphologyEx(X, cv2.MORPH_CLOSE, np.ones((1, int(round(8 / px)) | 1), "u1")), (0, 0), 1.2 / px)
        Y = np.maximum(Y, 0.93 * Y2)
        Y = cv2.GaussianBlur(Y, (0, 0), sigmaX=0.9 / px, sigmaY=0.35 / px)
        # keep the skin grain of the lid above
        hp = C - cv2.GaussianBlur(X, (0, 0), 2)
        sk = k & (sr < 1.2) & (dr > 4) & (dr < 9)
        gr = float(np.std(hp[sk])) if sk.sum() > 50 else 0.01
        rng = np.random.default_rng(5)
        nz = cv2.GaussianBlur(rng.normal(size=k.shape).astype("f4"), (0, 0), 1.1)
        Y = Y + (nz / nz.std() * min(gr, 0.02))[..., None]
        O = C * (1 - a[..., None]) + Y * a[..., None]
        li = (0.5 * np.exp(-((dr / 0.7) ** 2)) * k)[..., None]
        O = np.minimum(O, O * (1 - li) + np.array([0.05, 0.035, 0.03], "f4") * li)  # the lash line, unbroken
        B[w] = np.where(k[..., None], np.clip(O, 0, 1), C)
        rep.append(
            dict(
                eye=eye, texels=int((a > 0.5).sum()), stretch_max=round(float(sr[a > 0.5].max()), 1) if (a > 0.5).any() else 0, texel_mm=round(px, 3)
            )
        )
    u8 = (B * 255 + 0.5).astype("u1")
    wr = Writer(d, b)
    fo = io.BytesIO()
    Image.fromarray(u8).save(fo, "PNG")
    d["images"][im] = {"mimeType": "image/png", "bufferView": wr.view(fo.getvalue())}
    wr.save(out)
    say(rep)
