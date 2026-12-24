"""Eye white that is not whiter than the skin around it.

In photos the white of the eye is at most as bright as the skin of a light face, greyer and pinker towards the corners; one even white looks like a doll.
Colour of the eye white only, the iris and the pupil are not touched."""

import io

import numpy as np
from PIL import Image

from . import say
from .glb_edit import Writer, accessor, image, load


def tone_eye_white(src, folder, out):
    d, b = load(src)
    w = Writer(d, b)
    z = np.load(folder + "/face.npz")
    iris = float(z["iris_r"] * z["s"])
    sm = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))
    A = 1.6
    n = 0
    for me in d["meshes"]:
        for p in me["primitives"]:
            m = d["materials"][p["material"]]
            if m.get("name") not in ("left_eye", "right_eye"):
                continue
            x = accessor(d, b, p["attributes"]["POSITION"]).astype(float)
            uv = accessor(d, b, p["attributes"]["TEXCOORD_0"])
            a = np.hypot(*(uv - 0.5).T) * 2 * A
            q = a > 0.7
            sol = np.linalg.lstsq(np.c_[2 * x[q], np.ones(q.sum())], (x[q] ** 2).sum(1), rcond=None)[0]
            ir = iris / np.sqrt(sol[3] + (sol[:3] ** 2).sum())
            i = d["textures"][m["pbrMetallicRoughness"]["baseColorTexture"]["index"]]["source"]
            T = np.asarray(image(d, b, i).convert("RGB")).astype(float)
            N = len(T)
            yy, xx = np.mgrid[:N, :N]
            r = np.hypot((xx + 0.5) / N - 0.5, (yy + 0.5) / N - 0.5) * 2 * A
            k = sm((r - ir * 1.02) / (ir * 0.12))
            c = sm((r - ir * 1.15) / 0.45)
            f = 1 - k[..., None] * (np.array([0.09, 0.10, 0.095]) + c[..., None] * np.array([0.07, 0.13, 0.12]))
            O = (T * f).round().clip(0, 255).astype("u1")
            assert (O[r < ir] == T[r < ir]).all(), "the iris changed"
            fo = io.BytesIO()
            Image.fromarray(O).save(fo, "PNG")
            d["images"][i] = {"mimeType": "image/png", "bufferView": w.view(fo.getvalue())}
            n += 1
            say(
                m["name"],
                "white next to the iris",
                O[(r > ir * 1.2) & (r < ir * 1.3)].mean(0).round(),
                "before",
                T[(r > ir * 1.2) & (r < ir * 1.3)].mean(0).round(),
                "| at 45 deg",
                O[(r > 0.78) & (r < 0.79)].mean(0).round(),
                "before",
                T[(r > 0.78) & (r < 0.79)].mean(0).round(),
            )
    assert n == 2
    w.save(out)
