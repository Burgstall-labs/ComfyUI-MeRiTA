"""Dark red instead of black inside the mouth, and dark instead of red in its depth.

Real cheeks let some light through, so the sides of an open mouth look dark red; a plain surface renderer leaves them black. The wall of the mouth cavity, and
half as much the gums, get a very faint red light of their own (emissive texture, core glTF), fading to nothing before the lips. No shape changes.

A real mouth has no wall at its end: behind the tongue it goes on into the throat, and what a light in front of the face reaches there never comes back.
The model ends in a wall a few centimetres behind the teeth, so the wall itself gets darker the further it is from the lips."""

import cv2
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from . import say
from .glb_edit import Writer, image, load
from .raster import raster


WALL = np.array([0.62, 0.23, 0.21])  # sRGB, the wet skin just inside the lips
THROAT = np.array([0.15, 0.045, 0.045])  # sRGB, where the mouth goes on into the throat
NEAR, FAR = 0.006, 0.026  # m from the lips, in the size of the head model: the wall is red up to NEAR and as dark as the throat from FAR on
GLOW_DEEP = 0.4  # the faint light of the wall at FAR and behind, as a share of that near the lips: the cheeks let light through, the throat does not


def inward(distance):
    """0 near the lips ... 1 in the depth of the mouth. distance: m from the lips, in the size of the head model"""
    x = np.clip((np.asarray(distance, float) - NEAR) / (FAR - NEAR), 0, 1)
    return x * x * (3 - 2 * x)


def wall_colour(distance):
    """(..., 3) sRGB colour of the wall of the mouth, by its distance from the lips"""
    x = inward(distance)[..., None]
    return WALL * (1 - x) + THROAT * x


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
    far = cKDTree(gw[lip]).query(gw)[0] / s
    e = np.where(G["mouth_sock"] & ~G["skin_exterior"], sm((far * 1000 - 1.5) / 5) * (1 - (1 - GLOW_DEEP) * inward(far)), 0)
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
