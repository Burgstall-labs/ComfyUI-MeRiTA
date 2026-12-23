"""Dark red instead of black inside the mouth.

Real cheeks let some light through, so the sides of an open mouth look dark red; a plain surface renderer leaves them black. The wall of the mouth cavity, and
half as much the gums, get a very faint red light of their own (emissive texture, core glTF), fading to nothing before the lips. No shape changes."""

import cv2
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from . import say
from .glb_edit import Writer, image, load
from .raster import raster


def light_mouth(src, folder, out):
    RGB = np.array([0.052, 0.0135, 0.012])
    z = np.load(folder + "/face.npz")
    G = np.load(folder + "/groups.npz")
    gw, Fp, tu, s = z["gw"].astype(float), z["Fp"], z["tu"].astype(float), float(z["s"])
    sm = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))
    R = 1024
    d, b = load(src)
    m = next(m for m in d["materials"] if m.get("name") == "gnm_face")
    assert "emissiveTexture" not in m
    lip = (G["upper_lip"] | G["lower_lip"]) & G["skin_exterior"]
    e = np.where(G["mouth_sock"] & ~G["skin_exterior"], sm((cKDTree(gw[lip]).query(gw)[0] * 1000 / s - 1.5) / 5), 0)
    fid, bc = raster(tu * R - 0.5, np.zeros((len(tu), 3)), R, R)
    k = fid >= 0
    v = np.zeros((R, R))
    v[k] = (e[Fp[fid[k]]] * bc[k]).sum(1)
    g = k.astype("f4")
    bl = cv2.GaussianBlur((v * g).astype("f4"), (0, 0), 1.5) / np.maximum(cv2.GaussianBlur(g, (0, 0), 1.5), 1e-3)
    v = np.where(k, v, np.where(cv2.GaussianBlur(g, (0, 0), 1.5) > 0.05, bl, 0))
    enc = lambda I: np.where(I <= 0.0031308, I * 12.92, 1.055 * np.maximum(I, 1e-6) ** (1 / 2.4) - 0.055)
    I = enc(v[..., None] * RGB)
    # the gums half as much; the teeth not at all
    q = next(m for m in d["materials"] if m.get("name") == "teeth_gums")
    T = np.asarray(
        image(d, b, d["textures"][q["pbrMetallicRoughness"]["baseColorTexture"]["index"]]["source"]).convert("RGB").resize((1024, 512))
    ).astype(float)
    gm = sm(((T[..., 0] - T[..., 1]) / T[..., 0] - 0.22) / 0.12)
    w = Writer(d, b)
    q["emissiveTexture"] = {"index": w.png(Image.fromarray((enc(0.5 * gm[..., None] * RGB) * 255).round().astype("u1")))}
    q["emissiveFactor"] = [1.0, 1.0, 1.0]
    t = w.png(Image.fromarray((I * 255).round().astype("u1")))
    m["emissiveTexture"] = {"index": t}
    m["emissiveFactor"] = [1.0, 1.0, 1.0]
    w.save(out)
    say("lit share of the texture", round(float((v > 0.05).mean()), 4), "largest sRGB", (I.reshape(-1, 3).max(0) * 255).round())
