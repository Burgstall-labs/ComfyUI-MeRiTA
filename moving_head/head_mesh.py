"""The head part of the bind-pose mesh and its front pictures for the landmark detector."""

import numpy as np
from PIL import Image

from . import say
from .glb_edit import accessor, image, load
from .raster import raster, shade, tex


SKULL = 0.235  # m from the head joint to the top of the head with ordinary hair (0.20 to 0.22 on the characters so far); the skeleton has one size


def head_joint(points, joints, weights, top=0.05):
    """number of the joint that carries the top of the head"""
    k = points[:, 1] > points[:, 1].max() - top
    return int(np.bincount(joints[k].ravel(), weights=weights[k].ravel()).argmax())


def joint_places(d, b):
    """(J, 3) of every joint in the bind pose"""
    inverse = accessor(d, b, d["skins"][0]["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1).astype("f8")
    return np.linalg.inv(inverse)[:, :3, 3]


def head_top(points, joints, weights, places):
    """height of the top of the head, below what stands high above it (an afro, a hat)"""
    return min(float(points[:, 1].max()), float(places[head_joint(points, joints, weights), 1]) + SKULL)


def head_mesh(src, folder):
    d, b = load(src)
    O = f"{folder}/"
    p = d["meshes"][0]["primitives"][0]
    a = p["attributes"]
    V = accessor(d, b, a["POSITION"]).astype("f8")
    NN = accessor(d, b, a["NORMAL"]).astype("f8")
    UV = accessor(d, b, a["TEXCOORD_0"])
    UV[:, 1] = 1 - UV[:, 1]
    F = accessor(d, b, p["indices"]).reshape(-1, 3).astype(int)
    J = np.c_[accessor(d, b, a["JOINTS_0"]), accessor(d, b, a["JOINTS_1"])]
    WT = np.c_[accessor(d, b, a["WEIGHTS_0"]), accessor(d, b, a["WEIGHTS_1"])]
    im = np.asarray(image(d, b).convert("RGB")).astype("f4") / 255
    top = head_top(V, J, WT, joint_places(d, b))
    say("height", np.ptp(V[:, 1]).round(3), "bbox", V.min(0).round(3), V.max(0).round(3), "tex", im.shape)
    keep = (V[F][:, :, 1] > top - 0.36).all(1)
    u = np.unique(F[keep])
    r = np.full(len(V), -1)
    r[u] = np.arange(len(u))
    f = r[F[keep]]
    v, n, uv = V[u], NN[u], UV[u]
    hd = v[:, 1] > top - 0.24
    c = np.array([v[hd, 0].mean(), top - 0.14])
    S, R = 1024 / 0.34, 1024
    s = np.stack(((v[:, 0] - c[0]) * S + R / 2, R / 2 - (v[:, 1] - c[1]) * S), 1)
    fid, bb = raster(s[f], v[f][:, :, 2], R, R)
    k = fid >= 0
    q = f[fid[k]]
    w = bb[k][..., None]
    t = np.ones((R, R, 3))
    g = np.ones((R, R, 3))
    P = np.full((R, R, 3), np.nan)
    t[k] = tex(im, (uv[q] * w).sum(1))
    g[k] = shade((n[q] * w).sum(1))[:, None]
    P[k] = (v[q] * w).sum(1)
    Image.fromarray((t * 255).astype("u1")).save(O + "char_tex.png")
    Image.fromarray((g * 255).astype("u1")).save(O + "char_geo.png")
    np.savez(O + "char.npz", v=v, f=f, uv=uv, N=n, P=P, c=c, S=S, W=R, sc=1.0, ids=u)
    jn = [d["nodes"][i].get("name") for i in d["skins"][0]["joints"]]
    fm = (v[:, 1] > top - 0.22) & (v[:, 2] > v[hd, 2].max() - 0.08)
    jj = J[u][fm]
    ww = WT[u][fm]
    tot = np.bincount(jj.ravel(), ww.ravel(), minlength=len(jn))
    o = np.argsort(-tot)[:6]
    say("face joints", [(int(i), jn[i], round(tot[i] / tot.sum(), 4)) for i in o])
