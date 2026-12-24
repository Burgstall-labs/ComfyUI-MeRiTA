"""Last step: make the file valid glTF.

Adds normals to the expressions and tangents to the parts that have a normal map (the eyes; Blender works them out itself, other viewers need them), and drops empty lists and data nothing
refers to any more. The result is read back and compared."""

import numpy as np

from . import say
from .glb_edit import Writer, accessor, image, load
from .moving_normals import add_moving_normals


def tidy(src, out):
    d, b = load(src)
    n0 = len(b)
    w = Writer(d, b)
    nt = 0
    for me in d["meshes"]:
        for p in me["primitives"]:
            m = d["materials"][p["material"]]
            x = m.get("extensions", {}).get("KHR_materials_clearcoat", {})
            if not ("normalTexture" in m or "clearcoatNormalTexture" in x) or "TANGENT" in p["attributes"]:
                continue
            a = p["attributes"]
            X, N, U = [accessor(d, b, a[k]).astype(float) for k in ("POSITION", "NORMAL", "TEXCOORD_0")]
            F = accessor(d, b, p["indices"]).reshape(-1, 3).astype(int)
            U = np.c_[U[:, 0], 1 - U[:, 1]]
            e1, e2 = X[F[:, 1]] - X[F[:, 0]], X[F[:, 2]] - X[F[:, 0]]
            u1, u2 = U[F[:, 1]] - U[F[:, 0]], U[F[:, 2]] - U[F[:, 0]]
            dt = u1[:, 0] * u2[:, 1] - u2[:, 0] * u1[:, 1]
            sg = np.sign(dt)[:, None]
            tf = (e1 * u2[:, 1:] - e2 * u1[:, 1:]) * sg
            bf = (e2 * u1[:, :1] - e1 * u2[:, :1]) * sg
            T = np.zeros_like(X)
            B = np.zeros_like(X)
            for j in range(3):
                np.add.at(T, F[:, j], tf)
                np.add.at(B, F[:, j], bf)
            T -= N * (T * N).sum(1, keepdims=True)
            l = np.linalg.norm(T, axis=1)
            bad = l < 1e-12
            T[bad] = np.cross(N[bad], [0, 1, 0])
            T /= np.linalg.norm(T, axis=1, keepdims=True)
            h = np.where((np.cross(N, T) * B).sum(1) < 0, -1.0, 1.0)
            a["TANGENT"] = w.accessor(np.c_[T, h].astype("f4"), "VEC4", 34962)
            nt += 1
    say("targets with normals", add_moving_normals(d, b))
    for k in [k for k, v in d.items() if isinstance(v, list) and not v]:
        del d[k]
    # textures and pictures nothing refers to any more
    tx = []

    def walk(x):
        if isinstance(x, dict):
            for k, v in x.items():
                if k.endswith("Texture") and isinstance(v, dict) and "index" in v:
                    tx.append(v)
                walk(v)
        elif isinstance(x, list):
            [walk(v) for v in x]

    walk(d["materials"])
    ut = sorted({v["index"] for v in tx})
    tm = {o: i for i, o in enumerate(ut)}
    for v in {id(v): v for v in tx}.values():
        v["index"] = tm[v["index"]]
    d["textures"] = [d["textures"][i] for i in ut]
    src_ = lambda q: q.get("extensions", {}).get("EXT_texture_webp", q)
    ui = sorted({s["source"] for q in d["textures"] for s in (q, src_(q)) if "source" in s})
    im_ = {o: i for i, o in enumerate(ui)}
    for q in d["textures"]:
        for s in {id(s): s for s in (q, src_(q)) if "source" in s}.values():
            s["source"] = im_[s["source"]]
    say("pictures", len(d["images"]), "->", len(ui))
    d["images"] = [d["images"][i] for i in ui]
    used = set()
    for me in d["meshes"]:
        for p in me["primitives"]:
            used |= {*p["attributes"].values(), p["indices"], *[i for t in p.get("targets", []) for i in t.values()]}
    for s in d.get("skins", []):
        used.add(s["inverseBindMatrices"])
    for q in d.get("animations", []):
        for s in q["samplers"]:
            used |= {s["input"], s["output"]}
    used = sorted(used)
    am = {o: i for i, o in enumerate(used)}
    acs = [d["accessors"][i] for i in used]
    # whatever refers to data: accessors, the two lists of a sparse one, pictures
    views = [x for a in acs for x in (a, *[a["sparse"][k] for k in ("indices", "values") if "sparse" in a]) if "bufferView" in x] + d.get("images", [])
    vs = sorted({x["bufferView"] for x in views})
    vm = {}
    nb = bytearray()
    nv = []
    for v in vs:
        q = dict(d["bufferViews"][v])
        o = q.get("byteOffset", 0)
        dat = b[o : o + q["byteLength"]]
        while len(nb) % 4:
            nb.append(0)
        q["byteOffset"] = len(nb)
        nb.extend(dat)
        vm[v] = len(nv)
        nv.append(q)
    for x in views:
        x["bufferView"] = vm[x["bufferView"]]
    for me in d["meshes"]:
        for p in me["primitives"]:
            p["attributes"] = {k: am[i] for k, i in p["attributes"].items()}
            p["indices"] = am[p["indices"]]
            p.update({"targets": [{k: am[i] for k, i in t.items()} for t in p["targets"]]} if "targets" in p else {})
    for s in d.get("skins", []):
        s["inverseBindMatrices"] = am[s["inverseBindMatrices"]]
    for q in d.get("animations", []):
        for s in q["samplers"]:
            s["input"], s["output"] = am[s["input"]], am[s["output"]]
    d["accessors"], d["bufferViews"] = acs, nv
    w.b = nb
    w.save(out)
    # read back: everything except the new tangents and normals of the expressions is the same data
    o, ob = load(src)
    c, cb = load(out)
    for m1, m2 in zip(o["meshes"], c["meshes"]):
        for p1, p2 in zip(m1["primitives"], m2["primitives"]):
            assert (
                all((accessor(o, ob, i) == accessor(c, cb, p2["attributes"][k])).all() for k, i in p1["attributes"].items())
                and (accessor(o, ob, p1["indices"]) == accessor(c, cb, p2["indices"])).all()
                and all(
                    (accessor(o, ob, i) == accessor(c, cb, t2[k])).all()
                    for t1, t2 in zip(p1.get("targets", []), p2.get("targets", []))
                    for k, i in t1.items()
                    if k != "NORMAL"
                )
            )
    for q1, q2 in zip(o["animations"], c["animations"]):
        assert all(
            (accessor(o, ob, s1[k]) == accessor(c, cb, s2[k])).all() for s1, s2 in zip(q1["samplers"], q2["samplers"]) for k in ("input", "output")
        )
    assert all((np.asarray(image(o, ob, i)) == np.asarray(image(c, cb, j))).all() for j, i in enumerate(ui))
    use = lambda D, B: [
        (m.get("name"), k, D["textures"][v["index"]])
        for m in D["materials"]
        for k, v in [*m.items(), *m.get("pbrMetallicRoughness", {}).items(), *[y for x in m.get("extensions", {}).values() for y in x.items()]]
        if k.endswith("Texture")
    ]
    or_, nw_ = use(o, ob), use(c, cb)
    assert len(or_) == len(nw_) and all(x[:2] == y[:2] and ui[src_(y[2])["source"]] == src_(x[2])["source"] for x, y in zip(or_, nw_))
    say("tangents added to", nt, "parts; MB", round(n0 / 1e6, 1), "->", round(len(nb) / 1e6, 1), "; everything else identical")
