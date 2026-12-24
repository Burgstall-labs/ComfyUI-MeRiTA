"""Give the eyeballs the reflection of a cornea.

The eyeball is one plain sphere, with the iris as a hollow in it, so a light mirrors in it too large and on the wrong side. A real cornea bulges: its radius is
7.8 mm for an iris of 5.85 mm radius. Only a glossy coat with a normal map gets that shape; positions, lids and gaze stay, so nothing can come through the lids.
"""

import numpy as np
from PIL import Image

from . import say
from .glb_edit import Writer, accessor, load


def add_cornea(src, folder, out):
    d, b = load(src)
    w = Writer(d, b)
    z = np.load(folder + "/face.npz")
    iris = float(z["iris_r"] * z["s"])
    sm = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))
    N_ = 1024
    AMAX = 1.6
    n = 0
    for me in d["meshes"]:
        for p in me["primitives"]:
            m = d["materials"][p["material"]]
            if m.get("name") not in ("left_eye", "right_eye"):
                continue
            x = accessor(d, b, p["attributes"]["POSITION"]).astype(float)
            uv = accessor(d, b, p["attributes"]["TEXCOORD_0"])
            a = np.hypot(*(uv - 0.5).T) * 2 * AMAX
            q = a > 0.7
            sol = np.linalg.lstsq(np.c_[2 * x[q], np.ones(q.sum())], (x[q] ** 2).sum(1), rcond=None)[0]
            rad = np.sqrt(sol[3] + (sol[:3] ** 2).sum())
            ir = iris / rad
            yy, xx = np.mgrid[0:N_, 0:N_]
            dx, dy = (xx + 0.5) / N_ - 0.5, 0.5 - (yy + 0.5) / N_
            r = np.hypot(dx, dy) * 2 * AMAX  # angle from the optical axis; image right and up are the surface's right and up
            f = np.arcsin(np.clip(np.sin(np.minimum(r, ir * 1.25)) / np.sin(ir) * 5.85 / 7.8, 0, 0.95))
            f = f + (r - f) * sm((r - ir * 0.98) / (ir * 0.6))
            # what the surface really does there: outward tilt of the stored normals as a function of the angle
            c = sol[:3]
            ax = (x[a < a.min() + 0.05] - c).mean(0)
            ax /= np.linalg.norm(ax)
            n0 = accessor(d, b, p["attributes"]["NORMAL"]).astype(float)
            e = (x - c) - ((x - c) @ ax)[:, None] * ax
            e /= np.maximum(np.linalg.norm(e, axis=1), 1e-9)[:, None]
            g = np.arctan2((n0 * e).sum(1), n0 @ ax)
            k = (a < 1.5) & (a > 0.02)
            o = np.argsort(a[k])
            bins = np.round(a[k][o] / 0.02).astype(int)
            ub = np.unique(bins)
            gx = np.r_[0, [a[k][o][bins == u].mean() for u in ub]]
            gy = np.r_[0, [np.median(g[k][o][bins == u]) for u in ub]]
            say(
                "tilt of the surface, deg",
                dict(zip(np.degrees(gx[:14]).round(0).astype(int).tolist(), np.degrees(gy[:14]).round(0).astype(int).tolist())),
            )
            t = f - np.interp(r, gx, gy)
            t = np.where(r > 1.45, 0, t)
            h = np.maximum(np.hypot(dx, dy), 1e-9)
            nm = np.stack((np.sin(t) * dx / h, np.sin(t) * dy / h, np.cos(t)), 2)
            tx = w.png(Image.fromarray(np.round((nm * 0.5 + 0.5) * 255).astype("u1")))
            m.setdefault("extensions", {})["KHR_materials_specular"] = {"specularFactor": 0.0}
            m["extensions"]["KHR_materials_clearcoat"] = {
                "clearcoatFactor": 1.0,
                "clearcoatRoughnessFactor": 0.04,
                "clearcoatNormalTexture": {"index": tx},
            }
            n += 1
            say(
                m["name"],
                "radius mm",
                round(rad * 1000, 2),
                "iris deg",
                round(np.degrees(ir), 1),
                "largest tilt deg",
                round(np.degrees(np.abs(t).max()), 1),
            )
    assert n == 2
    d["extensionsUsed"] = sorted({*d.get("extensionsUsed", []), "KHR_materials_clearcoat", "KHR_materials_specular"})
    w.save(out)
