"""Natural tooth shade instead of one flat white.

Warmer and darker at the gum, slightly greyer and see-through at the edge of the front teeth, canines and back teeth a little darker, faint streaks. The middle
of the crown is about VITA A1-A2, the most common natural shades. Colour only: shape, length and the gum line stay exactly as they are."""

import io

import cv2
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from . import say
from . import gnm, gumline
from .glb_edit import Writer, image, load
from .raster import raster


def colour_teeth(src, folder, models, out):
    z = np.load(folder + "/face.npz")
    G = np.load(folder + "/groups.npz")
    G = {k: G[k] for k in G.files}
    v, F = z["gw"].astype(float), z["F"]
    mdl = gnm.shape(models)
    TV = mdl()
    uv = mdl.triangle_uvs
    sm = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))

    def lin(L, a, b):
        c = cv2.cvtColor(np.array([[[L, a, b]]], "f4"), cv2.COLOR_LAB2RGB)[0, 0].astype(float)
        return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)

    d, b = load(src)
    mt = next(m for m in d["materials"] if m.get("name") == "teeth_gums")
    im = d["textures"][mt["pbrMetallicRoughness"]["baseColorTexture"]["index"]]["source"]
    A = np.asarray(image(d, b, im).convert("RGB")).astype("f4") / 255
    A = np.where(A <= 0.04045, A / 12.92, ((A + 0.055) / 1.055) ** 2.4)
    R = A.shape[0]
    old = A.copy()
    rep = []
    for h, J in enumerate(gumline.fit(v, F, G, TV)):
        s = G[J["q"]][F].all(1)
        f = F[s]
        u = uv[s].astype("f8") % 1.0
        u[..., 1] = 1 - u[..., 1]
        fid, bc = raster(u * R - 0.5, np.zeros((len(f), 3)), R, R)
        k = fid >= 0
        q = f[fid[k]]
        P = (v[q] * bc[k][..., None]).sum(1)
        dd = gumline.field(J, P)
        gum = ~G["teeth"][q].any(1)
        dd = np.where(gum, np.minimum(dd, -0.0004), dd)
        dd = np.where(~G["gums"][q].any(1), np.maximum(dd, 0.0006), dd)
        w = sm(dd / 0.00024 + 0.5)[:, None]
        lab = J["lab"][cKDTree(J["pts"]).query(P, workers=8)[1]]
        mid = np.mean([t["c"][0] for t in J["teeth"]])
        x_ = np.array([t["c"][0] - mid for t in J["teeth"]])
        z_ = np.array([t["c"][2] for t in J["teeth"]])
        rank = np.zeros(len(x_), int)
        for sd in (x_ < 0, x_ >= 0):
            i = np.flatnonzero(sd)
            rank[i[np.argsort(-z_[i] + abs(x_[i]))]] = np.arange(len(i))  # 0 middle front tooth, 2 canine, then towards the back
        ln = np.array([abs(t["co"][0][0] - t["tip"]) for t in J["teeth"]])
        hh = np.clip(np.maximum(dd, 0) / ln[lab], 0, 1)
        r = rank[lab]
        L = np.full(len(P), 85.0)
        a = np.full(len(P), 1.0)
        bb = np.full(len(P), 12.0)
        ce = np.exp(-((hh / 0.30) ** 1.5))
        L -= 6 * ce
        a += 1.8 * ce
        bb += 4.5 * ce
        ed = sm((hh - 0.72) / 0.25) * (r < 2)
        L -= 3.5 * ed
        a -= 1.5 * ed
        bb -= 5 * ed
        L -= np.choose(np.minimum(r, 4), [0, 1, 3.5, 3, 4])
        bb += np.choose(np.minimum(r, 4), [0, 0.5, 3, 2, 2])
        rng = np.random.default_rng(3 + h)
        n = rng.normal(size=(R, R)).astype("f4")
        n = cv2.GaussianBlur(n, (0, 0), 14)
        n = (n / n.std())[k]
        L += 0.9 * n
        bb += 0.5 * n
        lb = np.stack([L, a, bb], 1).astype("f4")[None]
        c = cv2.cvtColor(lb, cv2.COLOR_LAB2RGB)[0].astype(float)
        c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
        B = A[:, h * R : (h + 1) * R]
        o = B[k]
        B[k] = o * (1 - w) + c * w
        m = k.astype("f4")
        X = B * m[..., None]
        for _ in range(3):
            g = cv2.GaussianBlur(m, (0, 0), 3)
            bl = cv2.GaussianBlur(X, (0, 0), 3) / np.maximum(g, 1e-4)[..., None]
            nw = (m == 0) & (g > 0.02)
            X[nw] = bl[nw]
            m[nw] = 1
        B[(m > 0) & ~k] = X[(m > 0) & ~k]
        rep.append([len(ln), np.round(ln[np.argsort(rank)][:2] * 1000, 1).tolist()])
        ch = np.abs(A[:, h * R : (h + 1) * R][k] - old[:, h * R : (h + 1) * R][k]).max(1)
        assert ch[w[:, 0] == 0].max() < 1e-6, "the gum changed"
    im8 = np.where(A <= 0.0031308, A * 12.92, 1.055 * np.maximum(A, 1e-6) ** (1 / 2.4) - 0.055)
    u8 = (im8.clip(0, 1) * 255).round().astype("u1")
    wr = Writer(d, b)
    fo = io.BytesIO()
    Image.fromarray(u8).save(fo, "PNG")
    d["images"][im] = {"mimeType": "image/png", "bufferView": wr.view(fo.getvalue())}
    wr.save(out)
    say("teeth per jaw, crown mm (not changed):", rep)
