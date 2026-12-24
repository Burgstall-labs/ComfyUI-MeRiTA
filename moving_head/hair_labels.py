"""Which vertices of the generated head are hair, and hair bound to the head bone so that it does not stretch with the shoulders.

Hair is outside the fitted GNM skin, coloured like the scalp rather than the garment or the skin, and connected to the hair above the eyes."""

from types import SimpleNamespace

import numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from . import say
from .glb_edit import Writer, accessor, image, load
from .head_mesh import head_joint, head_top, joint_places
from .raster import tex


def surface_colour(d, b, primitive, ids):
    """Colours that the texture gives to these vertices"""
    base = d["materials"][primitive["material"]]["pbrMetallicRoughness"]["baseColorTexture"]["index"]
    picture = np.asarray(image(d, b, d["textures"][base]["source"]).convert("RGB")).astype("f4") / 255
    return tex(picture, accessor(d, b, primitive["attributes"]["TEXCOORD_0"])[ids] * [1, -1] + [0, 1])  # for tex v runs upwards


def label_hair(src, folder, length=None):
    """Hair and garment vertices of the head part of a character, with the values the next steps need.
    length: how far down long hair reaches, as a share of the height of the character"""
    d, b = load(src)
    p = d["meshes"][0]["primitives"][0]
    a = p["attributes"]
    V = accessor(d, b, a["POSITION"]).astype("f8")
    z = np.load(folder + "/fit.npz")
    G = np.load(folder + "/groups.npz")
    v = z["v"]
    sk = np.flatnonzero(G["skin_exterior"])
    Js = np.c_[accessor(d, b, a["JOINTS_0"]), accessor(d, b, a["JOINTS_1"])].astype(int)
    Ws = np.c_[accessor(d, b, a["WEIGHTS_0"]), accessor(d, b, a["WEIGHTS_1"])].astype("f8")
    top, hj = head_top(V, Js, Ws, joint_places(d, b)), head_joint(V, Js, Ws)
    end = None if length is None else V[:, 1].max() - length * np.ptp(V[:, 1])  # height of the ends of long hair
    ids = np.flatnonzero(V[:, 1] > (top - 0.46 if end is None else min(top - 0.46, end - 0.14)))
    X = V[ids]
    C = surface_colour(d, b, p, ids)
    lab = np.c_[C.sum(1) / 3, C[:, 0] - C[:, 1], C[:, 1] - C[:, 2]] * [0.6, 1.6, 1.6]
    dn, j = cKDTree(v[sk]).query(X)
    chin = v[np.flatnonzero(G["chin_region"])][:, 1].min()
    eyes = v[G["eyes"]][:, 1].mean()
    face = G["hockey_mask"][sk][j]
    S = {"hair": (X[:, 1] > eyes + 0.02) & ~face, "skin": face & (dn < 0.006) & (X[:, 1] < eyes) & (X[:, 1] > chin), "cloth": X[:, 1] < chin - 0.12}
    if end is not None:  # below the shoulders there is hair too: the garment is known by what comes under the hair
        S["cloth"] = (X[:, 1] < end - 0.02) & (X[:, 1] > end - 0.12) & (np.abs(X[:, 0] - np.median(v[sk][:, 0])) < 0.2)
    rng = np.random.default_rng(0)
    D = {k: np.sort(cKDTree(lab[rng.choice(np.flatnonzero(m), 4000)]).query(lab, k=12)[0], 1)[:, -1] for k, m in S.items()}
    raw = (D["hair"] < D["cloth"]).astype(float)
    rsk = (D["skin"] < np.minimum(D["hair"], D["cloth"])).astype(float)
    # skin is told apart by geometry (distance to the fitted skin), the garment by colour. Votes are averaged in space on a
    # 4 mm grid (each occupied cell counts once), so that single highlights cannot split the hair.
    gi = np.floor((X - X.min(0)) / 0.004).astype(int) + 3
    sh = tuple(gi.max(0) + 4)
    gf = np.ravel_multi_index(gi.T, sh)
    cn = np.bincount(gf, minlength=np.prod(sh)).astype("f4")
    oc = (cn > 0).astype("f4").reshape(sh)

    def field(x, mm):
        c = (np.bincount(gf, weights=x, minlength=len(cn)) / np.maximum(cn, 1)).astype("f4").reshape(sh)
        return (gaussian_filter(c, mm / 4, truncate=3) / np.maximum(gaussian_filter(oc, mm / 4, truncate=3), 1e-6)).ravel()[gf]

    sm = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))
    vote, vs = field(raw, 10), field(rsk, 10)
    cloth = (vote < 0.5) & (X[:, 1] < eyes)
    skn = ((dn < 0.006) | (vs > 0.6)) & (X[:, 1] < eyes)
    hair = ~cloth & ~skn & (X[:, 1] > (chin - 0.16 if end is None else end - 0.03))
    hair = (field(hair * 1.0, 6) > 0.5) & ~cloth
    # keep only what hangs together with the hair above the eyes
    g = np.round(X / 0.006).astype(int)
    hp = np.flatnonzero(hair)
    gu, gj = np.unique(g[hp], axis=0, return_inverse=True)
    gj = gj.ravel()
    pr = cKDTree(gu).query_pairs(1.8, output_type="ndarray")
    cc = connected_components(coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), shape=(len(gu), len(gu))), directed=False)[1][gj]
    main = np.bincount(cc[X[hp][:, 1] > eyes]).argmax()
    hair[hp[cc != main]] = False
    return SimpleNamespace(d=d, b=b, a=a, X=X, ids=ids, Js=Js, Ws=Ws, hj=hj, D=D, hair=hair, cloth=cloth, chin=chin, field=field, sm=sm)


def bind_hair(src, folder, out, length=None):
    """Write the character with its hair on the head bone. Long hair (see label_hair) lies on the shoulders: below the chin it keeps the weights it has"""
    q = label_hair(src, folder, length)
    d, b, a, X, ids, Js, Ws, hj, hair, cloth, chin, field, sm = q.d, q.b, q.a, q.X, q.ids, q.Js, q.Ws, q.hj, q.hair, q.cloth, q.chin, q.field, q.sm
    # head weight: a smooth field, full inside the hair, fading over about 2 cm into the skin below it; the garment is left alone
    kf = field(hair * 1.0, 9)
    k = np.where(cloth, sm((kf - 0.6) / 0.4), np.where(hair, sm((kf - 0.05) / 0.4), sm((kf - 0.05) / 0.6)))
    if length is not None:
        k *= sm((X[:, 1] - chin - 0.02) / 0.08)
    W8 = Ws[ids] * (1 - k[:, None])
    J8 = Js[ids].copy()
    is_ = J8 == hj
    has = is_.any(1)
    slot = np.where(has, is_.argmax(1), W8.argmin(1))
    q = np.arange(len(ids))
    lost = np.where(has, 0, W8[q, slot])
    W8[q, slot] = np.where(has, W8[q, slot], 0) + k + lost * (k > 0)
    keep = k > 0
    W8[~keep] = Ws[ids][~keep]
    J8[q[keep], slot[keep]] = hj
    W8 /= W8.sum(1, keepdims=True)
    before = 1 - (Ws[ids] * (Js[ids] == hj)).sum(1)
    Jn, Wn = Js.copy(), Ws.copy()
    Jn[ids], Wn[ids] = J8, W8

    def put(i, x):
        ac = d["accessors"][i]
        o = d["bufferViews"][ac["bufferView"]].get("byteOffset", 0) + ac.get("byteOffset", 0)
        assert "byteStride" not in d["bufferViews"][ac["bufferView"]]
        y = x.astype(accessor(d, b, i).dtype)
        b[o : o + y.nbytes] = y.tobytes()

    for nme, lo in (("0", 0), ("1", 4)):
        put(a["JOINTS_" + nme], Jn[:, lo : lo + 4])
        put(a["WEIGHTS_" + nme], Wn[:, lo : lo + 4])
    Writer(d, b).save(out)
    say(
        "head bone",
        hj,
        "hair vertices",
        int(hair.sum()),
        "of",
        len(ids),
        "| hair with >10% other bones before",
        int((before[hair] > 0.1).sum()),
        "after",
        int(((1 - (W8 * (J8 == hj)).sum(1))[hair] > 0.1).sum()),
        "| lowest hair below chin mm",
        round(float((chin - X[hair][:, 1].min()) * 1000)),
    )
