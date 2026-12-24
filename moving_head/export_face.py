"""Write the new face, teeth, tongue and eyes into the animated GLB."""

import os

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rn

from . import gnm, say, tongue
from .glb_edit import Writer, accessor, load
from .head_mesh import head_joint, head_top, joint_places


def timing(count, start, clip, ease=24):
    """Frame of the clip and share of the expression for every frame of the animation: from rest it leads over some frames to the first frame of the clip,
    and back to rest when the animation is longer"""
    k = np.arange(count) - start
    x = np.clip(np.minimum(1 + k / max(min(ease, start), 1), 1 - (k - clip + 1) / ease), 0, 1)
    return np.clip(k, 0, clip - 1), x * x * (3 - 2 * x)


def export_face(src, folder, models, gaze, out, start, frames_in_clip=None, fps=24.0):
    """gaze: rotation vectors of both eyes per clip frame; start: animation frame of the first clip frame; frames_in_clip: rows of the drive that belong to the clip (the rest only place the teeth)"""
    z = np.load(folder + "/face.npz")
    c = np.load(folder + "/char.npz")
    G = np.load(folder + "/groups.npz")
    m = gnm.shape(models)
    gw, F, MT, wt, MB, ki, Fp, tu, gn, mv, bdg, R = [z[k] for k in ("gw", "F", "MT", "wt", "MB", "ki", "Fp", "tu", "gn", "mv", "bdg", "R")]
    K = len(MT)
    d, b = load(src)
    w = Writer(d, b)
    p = d["meshes"][0]["primitives"][0]
    a = p["attributes"]
    skin = d["skins"][0]
    Fo = accessor(d, b, p["indices"]).reshape(-1, 3).astype(int)
    cols = {k: accessor(d, b, i) for k, i in a.items()}
    V = cols["POSITION"]
    ids = c["ids"]
    inhead = np.zeros(len(V), bool)
    inhead[ids] = True
    cf = c["f"]
    top = head_top(V, np.c_[cols["JOINTS_0"], cols["JOINTS_1"]], np.c_[cols["WEIGHTS_0"], cols["WEIGHTS_1"]], joint_places(d, b))
    isold = inhead[Fo].all(1) & (V[Fo][:, :, 1] > top - 0.36).all(1)
    assert isold.sum() == len(cf)
    kept = cf[ki]
    mvf = mv[kept].any(1)
    body = np.concatenate([Fo[~isold], ids[kept[~mvf]]])
    near = kept[mvf]
    AB, EB = 34962, 34963

    def prim(attrs, idx, mat, morph=None, mnorm=None):
        q = {"attributes": {}, "indices": w.accessor(idx.reshape(-1).astype("u4"), "SCALAR", EB), "material": mat, "mode": 4}
        ty = {"POSITION": "VEC3", "NORMAL": "VEC3", "TEXCOORD_0": "VEC2"}
        for k, x in attrs.items():
            q["attributes"][k] = w.accessor(x, ty.get(k, "VEC4"), AB, k == "POSITION")
        if morph is not None:
            q["targets"] = [{"POSITION": w.accessor(morph[i].astype("f4"), "VEC3", AB, True)} for i in range(K)]
        return q

    if os.path.exists(folder + "/base_albedo.png"):
        d["materials"][p["material"]]["pbrMetallicRoughness"]["baseColorTexture"]["index"] = w.png(Image.open(folder + "/base_albedo.png"))
    p["indices"] = w.accessor(body.reshape(-1).astype("u4"), "SCALAR", EB)

    def mat(name, rgb=(1, 1, 1), rough=0.6, tx=None):
        x = {"name": name, "pbrMetallicRoughness": {"baseColorFactor": [*map(float, rgb), 1.0], "roughnessFactor": rough, "metallicFactor": 0.0}}
        if tx is not None:
            x["pbrMetallicRoughness"]["baseColorTexture"] = {"index": tx}
        d["materials"].append(x)
        return len(d["materials"]) - 1

    # original surface next to the face, now with morphs
    u = np.unique(near)
    r = np.full(len(c["v"]), -1)
    r[u] = np.arange(len(u))
    nearat = {k: x[ids[u]] for k, x in cols.items()}
    nearat.update(POSITION=z["cv2"][u], NORMAL=z["cN2"][u])
    prims = [prim(nearat, r[near], 0, MB[:, u])]
    # skin weights of the new parts: smooth copy from the generated face
    nj = len(skin["joints"])
    J = np.c_[cols["JOINTS_0"], cols["JOINTS_1"]][ids].astype(int)
    WW = np.c_[cols["WEIGHTS_0"], cols["WEIGHTS_1"]][ids]
    dd, jn = cKDTree(c["v"]).query(gw, k=8)
    iw = 1 / np.maximum(dd, 5e-4)
    iw /= iw.sum(1, keepdims=True)
    dense = np.zeros((len(gw), nj), "f4")
    for q in range(8):
        for h in range(8):
            np.add.at(dense, (np.arange(len(gw)), J[jn[:, q], h]), WW[jn[:, q], h] * iw[:, q])
    lips = (G["upper_lip"] | G["lower_lip"]) & G["skin_exterior"]
    inner = G["mouth_sock"] | G["upper_teeth_and_gums"] | G["lower_teeth_and_gums"] | G["tongue"]
    dense[inner] = dense[lips].mean(0)
    say(
        "lip weights",
        {int(i): round(float(dense[lips].mean(0)[i]), 3) for i in np.argsort(-dense[lips].mean(0))[:4]},
        "lid weights",
        {int(i): round(float(dense[G["eye_sockets"]].mean(0)[i]), 3) for i in np.argsort(-dense[G["eye_sockets"]].mean(0))[:4]},
    )
    o = np.argsort(-dense, 1)[:, :8]
    ow = np.take_along_axis(dense, o, 1)
    ow /= ow.sum(1, keepdims=True)
    jt = cols["JOINTS_0"].dtype

    def sk(ix):
        return {
            "JOINTS_0": o[ix, :4].astype(jt),
            "WEIGHTS_0": ow[ix, :4].astype("f4"),
            "JOINTS_1": o[ix, 4:].astype(jt),
            "WEIGHTS_1": ow[ix, 4:].astype("f4"),
        }

    # face skin: UV-split vertices, border ring tucked just under the generated surface, border normals shared with it
    key = np.c_[Fp.reshape(-1), np.round(tu.reshape(-1, 2) * 1e6).astype(int)]
    uq, inv = np.unique(key, axis=0, return_inverse=True)
    vi = uq[:, 0]
    uvx = (uq[:, 1:] / 1e6).astype("f4")
    sm = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))
    ob = c["N"][jn[:, 0]]
    nb = gn + (ob - gn) * sm((0.010 - bdg) / 0.010)[:, None]
    nb /= np.linalg.norm(nb, axis=1, keepdims=True)
    pos = gw - gn * (0.0008 * sm((0.003 - bdg) / 0.003))[:, None]
    face_t = w.png(Image.open(folder + "/face_albedo.png"))
    prims.append(
        prim(
            {"POSITION": pos[vi].astype("f4"), "NORMAL": nb[vi].astype("f4"), "TEXCOORD_0": uvx, **sk(vi)},
            inv.reshape(-1, 3),
            mat("gnm_face", rough=0.8, tx=face_t),
            MT[:, vi],
        )
    )

    def part(sel, material, morph=True, extra=None):
        f = F[sel]
        q = np.unique(f)
        r = np.full(len(gw), -1)
        r[q] = np.arange(len(q))
        at = {"POSITION": gw[q].astype("f4"), "NORMAL": gn[q].astype("f4")}
        at.update(extra[0](q) if extra else {})
        at.update(extra[1](q) if extra and len(extra) > 1 else sk(q))
        return prim(at, r[f], material, MT[:, q] if morph else None)

    TF, TU = z["TF"], z["TU"]
    key = np.c_[TF.reshape(-1), np.round(TU.reshape(-1, 2) * 1e6).astype(int)]
    tq, ti_ = np.unique(key, axis=0, return_inverse=True)
    tv = tq[:, 0]
    prims += [
        prim(
            {
                "POSITION": gw[tv].astype("f4"),
                "NORMAL": gn[tv].astype("f4"),
                "TEXCOORD_0": np.stack((tq[:, 1] / 1e6, 1 - tq[:, 2] / 1e6), 1).astype("f4"),
                **sk(tv),
            },
            ti_.reshape(-1, 3),
            mat("teeth_gums", rough=0.24, tx=w.png(Image.open(folder + "/teeth_albedo.png"))),
            MT[:, tv],
        )
    ]
    GF, GU = tongue.bake(gw, gn, F, G, m.triangle_uvs, folder + "/tongue_albedo.png")
    key = np.c_[GF.reshape(-1), np.round(GU.reshape(-1, 2) * 1e6).astype(int)]
    gq, gi = np.unique(key, axis=0, return_inverse=True)
    gv_ = gq[:, 0]
    prims.append(
        prim(
            {"POSITION": gw[gv_].astype("f4"), "NORMAL": gn[gv_].astype("f4"), "TEXCOORD_0": (gq[:, 1:] / 1e6).astype("f4"), **sk(gv_)},
            gi.reshape(-1, 3),
            mat("tongue", rough=0.42, tx=w.png(Image.open(folder + "/tongue_albedo.png"))),
            MT[:, gv_],
        )
    )
    d["meshes"].append({"name": "gnm_face", "primitives": prims, "weights": [0.0] * K})
    d["nodes"].append({"name": "gnm_face", "mesh": len(d["meshes"]) - 1, "skin": 0})
    fn = len(d["nodes"]) - 1
    d["scenes"][0]["nodes"].append(fn)
    # eyes: one joint per eyeball under the head bone, radial iris texture
    an = d["animations"][0]
    tacc = an["samplers"][0]["input"]
    times = accessor(d, b, tacc)
    nf = len(times)
    ibm = accessor(d, b, skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)
    HB = head_joint(c["v"], J, WW)
    Bh = np.linalg.inv(ibm[HB])
    parent = skin["joints"][HB]
    ibl = list(ibm)
    nv_ = frames_in_clip or len(wt)
    frames, share = timing(nf, start, nv_, round(fps))
    iris = z["iris"]
    ep = []
    N = 512
    yy, xx = np.mgrid[0:N, 0:N]
    for e_i, name in ((2, "left_eye"), (3, "right_eye")):
        q = np.flatnonzero(G[name] & G["eye_interiors"])
        cen = gw[G[name] & G["scleras"]].mean(0)
        sc = G["scleras"][q]
        sol = np.linalg.lstsq(np.c_[2 * gw[q][sc], np.ones(sc.sum())], (gw[q][sc] ** 2).sum(1), rcond=None)[0]
        cen = sol[:3]
        rad = np.sqrt(sol[3] + (cen**2).sum())
        ax = gw[q][G["irises"][q]].mean(0) - cen
        ax /= np.linalg.norm(ax)
        t1 = np.cross([0, 1, 0], ax)
        t1 /= np.linalg.norm(t1)
        t2 = np.cross(ax, t1)
        dv = gw - cen
        ln = np.maximum(np.linalg.norm(dv, axis=1), 1e-9)
        ang = np.arccos(np.clip(dv @ ax / ln, -1, 1))
        phi = np.arctan2(dv @ t2, dv @ t1)
        ir = ang[q][G["irises"][q]].max()
        pu = ang[q][G["pupils"][q]].max() if (G["pupils"][q]).any() else ir * 0.4
        ir = float(z["iris_r"] * z["s"]) / rad
        pu = 0.36 * ir
        amax = 1.6
        ruv = lambda ix: np.stack((0.5 + 0.5 * ang[ix] / amax * np.cos(phi[ix]), 0.5 - 0.5 * ang[ix] / amax * np.sin(phi[ix])), 1).astype("f4")
        rr = np.hypot((xx + 0.5) / N - 0.5, (yy + 0.5) / N - 0.5) * 2 * amax
        th = np.arctan2(yy - N / 2, xx - N / 2)
        rng = np.random.default_rng(1)
        fib = sum(rng.normal() * np.cos(k * th + rng.uniform(0, 6.3)) for k in range(18, 60)) / 12
        st = lambda a, b_, x: sm((x - a) / (b_ - a))
        tex_ = np.full((N, N, 3), [0.80, 0.77, 0.74]) * (1 - 0.25 * st(0.55, 1.3, rr))[..., None] * np.array([1, 0.97, 0.95])
        ic = np.clip(iris * (1.25 - 0.55 * np.abs((rr - pu) / (ir - pu) - 0.45))[..., None] * (1 + 0.16 * fib)[..., None], 0, 1)
        tex_ = tex_ + (ic - tex_) * (1 - st(ir * 0.95, ir * 1.05, rr))[..., None]
        lim = np.exp(-(((rr - ir * 0.95) / (ir * 0.08)) ** 2)) * 0.55
        tex_ *= (1 - lim)[..., None]
        tex_ = tex_ + (np.array([0.015, 0.012, 0.012]) - tex_) * (1 - st(pu * 0.92, pu * 1.08, rr))[..., None]
        im = Image.fromarray((np.clip(tex_, 0, 1) * 255).astype("u1"))
        im.save(f"{folder}/{name}.png")
        mt = mat(name, rough=0.12, tx=w.png(im))
        # the eyeball is one large sphere without a cornea bulge, so a softbox would mirror across half the iris: keep only a faint reflection
        d["materials"][mt].setdefault("extensions", {})["KHR_materials_specular"] = {"specularFactor": 0.2}
        if "KHR_materials_specular" not in d.setdefault("extensionsUsed", []):
            d["extensionsUsed"].append("KHR_materials_specular")
        L = np.linalg.inv(Bh) @ np.block([[np.eye(3), cen[:, None]], [np.zeros((1, 3)), 1]])
        ls = np.linalg.norm(L[:3, :3], axis=0)
        LR = L[:3, :3] / ls
        jid = len(skin["joints"])
        rv = Rn.from_rotvec(
            gaussian_filter1d(
                gaze[:, e_i - 2].astype("f8"), 1.5, axis=0, mode="nearest"  # relative to rest
            )
        ).as_matrix()
        rw = np.einsum("ab,nbc,dc->nad", R, rv, R)
        say(
            name,
            "radius mm",
            round(rad * 1000, 2),
            "iris/pupil rad",
            round(float(ir), 3),
            round(float(pu), 3),
            "gaze range deg",
            np.degrees(np.ptp(Rn.from_matrix(rw).as_rotvec(), axis=0)).round(1),
            "scale",
            ls.round(4),
        )
        qt = Rn.from_matrix(LR @ Rn.from_rotvec(Rn.from_matrix(rw[frames]).as_rotvec() * share[:, None]).as_matrix()).as_quat().astype("f4")
        for i in range(1, nf):
            if (qt[i] * qt[i - 1]).sum() < 0:
                qt[i] *= -1
        d["nodes"].append({"name": name, "translation": L[:3, 3].tolist(), "rotation": Rn.from_matrix(LR).as_quat().tolist(), "scale": ls.tolist()})
        ni = len(d["nodes"]) - 1
        d["nodes"][parent].setdefault("children", []).append(ni)
        skin["joints"].append(ni)
        T_ = np.eye(4)
        T_[:3, 3] = -cen
        ibl.append(T_)
        an["samplers"].append({"input": tacc, "output": w.accessor(qt, "VEC4"), "interpolation": "LINEAR"})
        an["channels"].append({"sampler": len(an["samplers"]) - 1, "target": {"node": ni, "path": "rotation"}})
        one = lambda ix, jid=jid: {
            "JOINTS_0": np.tile(np.array([jid, 0, 0, 0], jt), (len(ix), 1)),
            "WEIGHTS_0": np.tile(np.array([1, 0, 0, 0], "f4"), (len(ix), 1)),
        }
        ep.append(part((G[name] & G["eye_interiors"])[F].all(1), mt, False, (lambda ix: {"TEXCOORD_0": ruv(ix)}, one)))
    skin["inverseBindMatrices"] = w.accessor(np.stack(ibl).transpose(0, 2, 1).astype("f4").reshape(-1, 16), "MAT4")
    d["meshes"].append({"name": "gnm_eyes", "primitives": ep})
    d["nodes"].append({"name": "gnm_eyes", "mesh": len(d["meshes"]) - 1, "skin": 0})
    d["scenes"][0]["nodes"].append(len(d["nodes"]) - 1)
    wa = (wt[frames] * share[:, None]).astype("f4")
    an["samplers"].append({"input": tacc, "output": w.accessor(wa.reshape(-1), "SCALAR"), "interpolation": "LINEAR"})
    an["channels"].append({"sampler": len(an["samplers"]) - 1, "target": {"node": fn, "path": "weights"}})
    w.save(out)
    say("faces body/near/face", len(body), len(near), len(Fp), "frames", nf, "start", start, "MB", round(len(b) / 1e6, 1))
