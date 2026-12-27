"""Replace the generated hair lumps by a smooth hair body that carries the photographed hair, with fine strands on top.

Every number that differs between characters is measured from the portraits (strand direction, curliness, fuzz at the outline)."""

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import binary_fill_holes, distance_transform_edt as edt, gaussian_filter, map_coordinates
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rn

from . import say
from . import collar, creases, ear_paint, flat_uv, gnm, hairline, portrait_hair, relief, stains
from .glb_edit import Writer, accessor, image, load
from .hair_labels import label_hair
from .neck import code, distance, headwear, neck_paint, up_to_the_head
from .raster import out_of_sight, raster
from .texels import Texels
from .long_hair import ARMS, alike, below_the_chin, beside_the_face, calm_edge, closed, covers, deep_inside, ends, even_skin, falls, gaps, goes_on, hair_material, hangs_on, like_hair, loose_strands, mean_colour, on_the_neck, only_hangs, own_faces, shows, small_holes, solid, spots, stands_off, stays, strands, unseen, up_to_the_eyes, whole_neck, without_cloth
from .under_hair import border, buried, calm, cover, four_bones, hairline_holds, hang_from, lies_on_the_shoulders, moving_skin, raise_hair, reach


def vertex_colours(d, b, q):
    """colour of the texture at every point of a part (N, 3)"""
    base = d["materials"][q["material"]].get("pbrMetallicRoughness", {}).get("baseColorTexture")
    if base is None:
        return np.zeros((d["accessors"][q["attributes"]["POSITION"]]["count"], 3))
    picture = np.asarray(image(d, b, d["textures"][base["index"]]["source"]).convert("RGB")).astype("f4") / 255
    x, y = (accessor(d, b, q["attributes"]["TEXCOORD_0"]) * picture.shape[1::-1]).astype(int).T
    return picture[np.clip(y, 0, picture.shape[0] - 1), np.clip(x, 0, picture.shape[1] - 1)]


def photo_hair(src, bent, warp, first, photo_fit, models, portraits, crops, hair_masks, ear_masks, out, density=0.45, length=None, zoom=1.0):
    """src: GLB with the new face; bent: the head bent to the portraits, warp: its GNM head (npz); first: work folder of the first fit.
    portraits, hair_masks, ear_masks: view name (front, right, left, back) -> 1024x1024 picture or mask; crops: view name -> (x, y, side) of the crop in the sheet view, and under
    "figures" these sheet views themselves.
    For long hair the pictures hold all of the hair: length is how far down it reaches (share of the height), zoom the scale of these pictures against those of the head.
    """
    sm = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))
    unit = lambda x: x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)
    rep = {}
    rng = np.random.default_rng(0)
    # --- which vertices are hair
    labels = label_hair(bent, first, length)
    hj = labels.hj
    d, b = load(src)
    p = d["meshes"][0]["primitives"][0]
    old_picture = d["textures"][d["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"]["index"]]["source"]
    rest_of_face = [q for m_ in d["meshes"] if m_.get("name") == "gnm_face" for q in m_["primitives"] if q.get("material") == 0]
    rep["points_split_for_glints"] = flat_uv.separate_file(d, b, [p, *rest_of_face], image(d, b, old_picture).size[::-1])
    V = accessor(d, b, p["attributes"]["POSITION"]).astype("f8")
    F = accessor(d, b, p["indices"]).reshape(-1, 3).astype(int)
    # --- portraits and their cameras
    fit = np.load(first + "/fit.npz")
    ph = np.load(photo_fit)
    R0, T0, S0 = fit["R"], fit["t"], float(fit["s"])
    PV = {str(n): k for k, n in enumerate(ph["names"])}
    I = {n: portraits[n].astype("f4") / 255 for n in [*PV, "back"]}
    CAM = {n: ph["P"][PV[n]].astype("f8") for n in PV}

    def cam(n):
        return CAM[n]

    def pview(n, X):
        q = cam(n)
        Y = ((X - T0) @ R0 / S0 - ph["c0"]) @ Rn.from_rotvec(q[:3]).as_matrix().T
        k = np.exp(q[3]) / (1 - Y[:, 2] / float(ph["D"]))
        return np.stack((Y[:, 0] * k + q[4], -Y[:, 1] * k + q[5]), 1), Y[:, 2]

    def from_view(n, xy, height):
        """the place that pview shows at these pixels and this height"""
        q = cam(n)
        k = np.exp(q[3]) / (1 - height / float(ph["D"]))
        Y = np.stack(((xy[:, 0] - q[4]) / k, -(xy[:, 1] - q[5]) / k, height), 1)
        return (Y @ Rn.from_rotvec(q[:3]).as_matrix() + ph["c0"]) * S0 @ R0.T + T0

    AX = {n: R0 @ Rn.from_rotvec(cam(n)[:3]).as_matrix().T for n in PV}
    AXF = lambda n: R0 @ Rn.from_rotvec(cam(n)[:3]).as_matrix().T  # columns: right, up, towards the camera

    # the back view comes from the same sheet: same distance and scale as the side views, turned half round; its place is found from the outline
    z = np.load(first + "/groups.npz")
    gv = np.load(warp)["v"]
    sk = z["skin_exterior"]
    bx = crops
    bb_ = crops["back"]
    yaw = lambda n: Rn.from_rotvec(CAM[n][:3])
    fr = yaw("front")
    dirz = lambda r: (R0 @ r.as_matrix().T)[:, 2]
    fz = dirz(fr)
    half = Rn.from_euler("y", np.pi)
    CAM["back"] = np.r_[(half * fr).as_rotvec(), CAM["right"][3] + np.log(bx["right"][2] / bb_[2]), 512, 512]
    head = V[:, 1] > gv[z["chin_region"]][:, 1].max() + 0.01

    def ext(m):
        r = np.flatnonzero(m.any(1))
        t_ = r[0]
        x = np.flatnonzero(m[t_ : t_ + int(420 * zoom)].any(0))
        return np.array([(x[0] + x[-1]) / 2, t_, x[-1] - x[0]], float)

    fgb = ~portrait_hair.plain_background(I["back"])
    for it in range(3):
        q = np.round(pview("back", V[head])[0]).astype(int)
        k = ((q >= 0) & (q < 1024)).all(1)
        m = np.zeros((1024, 1024), bool)
        m[q[k, 1], q[k, 0]] = True
        a_ = ext(m)
        b_ = ext(fgb)
        CAM["back"][3] += np.clip(np.log(b_[2] / a_[2]), -0.05, 0.05) * (it == 0)
        CAM["back"][4:6] += (b_ - a_)[:2] if it else 0
    AX["back"] = AXF("back")
    PX = {n: float(np.exp(cam(n)[3])) / S0 / 1000 for n in I}
    say("pixels per mm", {n: round(v, 2) for n, v in PX.items()})
    HM = {n: hair_masks[n].copy() for n in I}
    EM = {n: ear_masks[n].copy() for n in I}
    BG = {n: portrait_hair.plain_background(I[n]) for n in I}
    HMF = {}
    for n in I:
        if EM[n].any():
            r_ = 0.35 * edt(EM[n]).max()
            EM[n] = (edt(~(edt(EM[n]) > r_)) <= r_) & EM[n]
            EM[n] = cv2.GaussianBlur(EM[n].astype("f4"), (0, 0), 0.8 * PX[n]) > 0.5
        HM[n] &= ~EM[n]
        HMF[n] = HM[n]
        if EM[n].any():
            r_ = edt(~EM[n]) < 1.2 * PX[n]
            ix = edt(r_, return_distances=False, return_indices=True)
            HMF[n] = HM[n][ix[0], ix[1]]
    say("hair pixels", {n: int(x.sum()) for n, x in HM.items()})
    hairy = portrait_hair.hairy_views(HM)
    # hair on the generated surface: what the portraits show there; hidden places follow their neighbours
    MS = [(p, V, F)] + [
        (q, accessor(d, b, q["attributes"]["POSITION"]).astype("f8"), accessor(d, b, q["indices"]).reshape(-1, 3).astype(int))
        for m_ in d["meshes"]
        if m_.get("name") == "gnm_face"
        for q in m_["primitives"]
        if q.get("material") == 0
    ]
    top = gv[sk][:, 1].max()
    floor_, aside = gv[z["chin_region"]][:, 1].min() - 0.14, 0.24
    if length is not None:
        floor_, aside = min(floor_, V[:, 1].max() - length * np.ptp(V[:, 1]) - 0.03), 0.30
    reg = [(v[:, 1] > floor_) & (np.abs(v - gv[sk].mean(0))[:, [0, 2]].max(1) < aside) for _, v, _ in MS]
    U = np.concatenate([v[r] for (_, v, _), r in zip(MS, reg)])
    UN = np.concatenate([accessor(d, b, q["attributes"]["NORMAL"]).astype("f8")[r] for (q, _, _), r in zip(MS, reg)])
    ow = np.concatenate([np.full(r.sum(), k) for k, r in enumerate(reg)])

    def fit_ear(m, zb, px, face, start=None):
        """the ear of the model is not exactly where the photographed ear is: slide and scale the outline to the step in depth around the ear of the model (mm).
        face: 1 when the face is on the right of the ear in the picture, else -1"""
        c_ = max(cv2.findContours(m.astype("u1"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)[:, 0].astype(float)
        c_ = np.stack(
            [np.interp(np.linspace(0, len(c_), 160, endpoint=False), np.arange(len(c_) + 1), np.r_[c_[:, k], c_[:1, k]]) for k in (0, 1)], 1
        )
        tg = np.roll(c_, -3, 0) - np.roll(c_, 3, 0)
        nr_ = unit(np.stack((tg[:, 1], -tg[:, 0]), 1))
        q = np.clip(np.round(c_ + nr_ * 4).astype(int), 0, 1023)
        nr_ *= 1 - 2 * (m[q[:, 1], q[:, 0]].mean() > 0.5)
        o = c_.mean(0)
        whole = ear_paint.whole(c_, px)
        ends_ = ear_paint.ends(c_) if whole else ()
        weight = np.where(whole & (nr_[:, 0] * face > 0.35), 0.3, 1.0)  # at the front the ear goes over into the cheek nearly without a step
        zf = np.where(zb > -9, zb, np.nan)
        zf = np.where(np.isnan(zf), np.nanmin(zf), zf) * S0 * 1000
        dv = lambda e, w_: (lambda a, b_: np.clip(zf[a[:, 1], a[:, 0]] - zf[b_[:, 1], b_[:, 0]], -1, 4))(
            *[np.clip(np.round(e + k * w_ * px * nr_).astype(int), 0, 1023) for k in (-1, 1)]
        )
        place = lambda x: (c_ - o) @ np.array([[x[2], 0], [x[4], x[3]]]) + o + np.array(x[:2]) * px

        def score(x, W_=(1.0, 2.0)):
            e = place(x)
            return (
                sum(ear_paint.fits(dv(e, w_), ends_, weight) for w_ in W_) / len(W_) - 0.001 * (x[0] ** 2 + x[1] ** 2) - 5 * (x[2] - 1) ** 2 - (x[3] - 1) ** 2 - 2 * x[4] ** 2
            )

        G = [
            (a, b_, s, u, k)
            for a in (range(-12, 13, 3) if start is None else start[0] + np.arange(-4, 5, 2))
            for b_ in (range(-12, 13, 3) if start is None else start[1] + np.arange(-6, 7, 3))
            for s in (0.9, 1.05, 1.2)
            for u in (0.9, 1.05, 1.2, 1.35)
            for k in (-0.15, 0, 0.15)
        ]
        sc = np.array([score(g_, (2.0, 3.5)) for g_ in G])
        B_ = []
        for g_ in ear_paint.apart(sc, np.array(G) / [4, 4, 0.12, 0.12, 0.12]) if whole else np.argsort(-sc)[:36:3]:
            x = G[g_]
            st = [2.0, 2.0, 0.07, 0.07, 0.07]
            for _ in range(7):
                for k in range(5):
                    x = max([tuple(v + (j * st[k] if i == k else 0) for i, v in enumerate(x)) for j in (-1, -0.5, 0, 0.5, 1)], key=score)
                st = [s * 0.65 for s in st]
            B_.append((score(x), x))
        x = max(B_)[1]
        e = ear_paint.ends_with_the_ear(place(x), zf, px) if whole else place(x)
        tt = np.arange(-5, 5.1, 0.5)
        # then every point of the outline moves to the step in depth next to it, neighbours together
        g_ = np.stack([dv(e + q * px * nr_, 1.2) for q in tt], 1) - 0.02 * tt**2
        n_ = len(e)
        A_ = np.zeros(len(tt))
        bk_ = []
        for i in range(3 * n_):
            s_ = np.stack([np.r_[-9e9, A_[:-1]], A_, np.r_[A_[1:], -9e9]]) - [[0.1], [0], [0.1]]
            k_ = s_.argmax(0)
            bk_.append(k_ - 1)
            A_ = s_[k_, np.arange(len(tt))] + g_[i % n_]
            A_ -= A_.max()
        k_ = int(A_.argmax())
        o_ = np.zeros(3 * n_)
        for i in range(3 * n_ - 1, -1, -1):
            o_[i] = tt[k_]
            k_ += bk_[i][k_]
        o_ = o_[n_ : 2 * n_]
        o_ = np.convolve(np.r_[o_[-3:], o_, o_[:3]], np.ones(7) / 7, "valid")
        e = e + o_[:, None] * px * nr_
        m_ = np.zeros((1024, 1024), "u1")
        cv2.fillPoly(m_, [np.round(e * 16).astype(np.int32)], 1, shift=4)
        return (e, c_), m_ > 0, [round(float(v), 2) for v in x] + [round(float(dv(c_, 1.2).mean()), 2), round(float(dv(e, 1.2).mean()), 2)]

    painted = False
    EF = {}
    EL = {}
    ZB = {}
    vo = np.zeros(len(U), bool)
    fa = [f[r[f].all(1)] for (_, _, f), r in zip(MS, reg)]
    vs = np.zeros(len(U))
    vw = np.zeros(len(U))
    SEEN = {}
    ve = np.zeros(len(U), bool)
    for n in I:
        zb = np.full((1024, 1024), -9.0)
        for (_, v, _), f in zip(MS, fa):
            xy, zz = pview(n, v)
            fd, fb = raster(xy[f], zz[f], 1024, 1024)
            k = fd >= 0
            zb[k] = np.maximum(zb[k], (zz[f[fd[k]]] * fb[k]).sum(1))
        ZB[n] = zb
        if n in ("right", "left") and EM[n].any():
            EL[n], EF[n], rep["ear_shift_mm_scale_" + n] = fit_ear(EM[n], zb, PX[n], 1 if n == "right" else -1)
    astray = ear_paint.mirrored(rep["ear_shift_mm_scale_right"], rep["ear_shift_mm_scale_left"]) if len(EL) == 2 else None
    if astray:
        n, start = astray
        EL[n], EF[n], rep["ear_shift_mm_scale_" + n] = fit_ear(EM[n], ZB[n], PX[n], 1 if n == "right" else -1, start)
        rep["ear_looked_for_again"] = n
    for n in I:
        zb = ZB[n]
        xy, zz = pview(n, U)
        q = np.clip(np.round(xy).astype(int), 0, 1023)
        s = zz > zb[q[:, 1], q[:, 0]] - 0.004 / S0
        SEEN[n] = s
        a = s * (sm((UN @ AX[n][:, 2] + 0.1) / 0.6) + 0.02) * portrait_hair.in_picture(xy, 1024)
        h_ = cv2.GaussianBlur(np.where(BG[n], np.nan_to_num(HM[n] * 1.0), HM[n] * 1.0).astype("f4"), (0, 0), 2)[q[:, 1], q[:, 0]]
        out_ = BG[n][q[:, 1], q[:, 0]]
        a = a * np.where(out_, 0.02, 1)
        vs += a * h_
        vw += a
        if n in ("right", "left") and EM[n].any():
            i_ = EF[n][q[:, 1], q[:, 0]]
            bk = (UN @ AX[n][:, 2] < -0.1) & (zz > zb[q[:, 1], q[:, 0]] - 0.012 / S0) & ~s
            ve |= i_ & (s | bk)
            vo = vo | (s & (edt(~EF[n]) > 0.8 * PX[n])[q[:, 1], q[:, 0]])
    kn = vw > 0.3
    pr = np.where(kn, vs / np.maximum(vw, 1e-6), 0)
    j_ = cKDTree(U[kn]).query(U, k=16, workers=8)[1]
    pr = 0.35 * pr * kn + (1 - 0.35 * kn) * pr[kn][j_].mean(1)
    gl_ = U.min(0) - 0.03
    gi = np.round((U - gl_) / 0.002).astype(int)
    gs = tuple(gi.max(0) + 16)
    gf = np.ravel_multi_index(gi.T, gs)
    cn = np.bincount(gf, minlength=np.prod(gs)).astype("f4")
    fld = lambda x, mm: (
        gaussian_filter((np.bincount(gf, weights=x, minlength=len(cn)) / np.maximum(cn, 1)).astype("f4").reshape(gs), mm / 2, truncate=3)
        / np.maximum(gaussian_filter((cn > 0).astype("f4").reshape(gs), mm / 2, truncate=3), 1e-6)
    ).ravel()[gf]
    pr = fld(pr, 3.0)
    vD = labels.D
    sk_ = (vD["skin"] < vD["hair"]).astype(float)
    jx = cKDTree(labels.X).query(U, distance_upper_bound=2e-5, workers=8)
    oks = np.isfinite(jx[0])
    skc = np.zeros(len(U))
    skc[oks] = sk_[jx[1][oks]]
    de = cKDTree(gv[z["ears"]]).query(U, workers=8)[0]
    EAR = ve & (de < 0.02)
    EAR |= (de < 0.008) & (cKDTree(U[EAR]).query(U, workers=8)[0] < 0.0035) & ~vo if EAR.any() else False
    hw = []
    TX = (
        np.asarray(
            image(d, b, d["textures"][d["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"]["index"]]["source"]).convert("RGB")
        ).astype("f4")
        / 255
    )
    th_, tw_ = TX.shape[:2]
    uvs = [accessor(d, b, q["attributes"]["TEXCOORD_0"]).astype("f8") for q, _, _ in MS]
    first_ = np.cumsum([0] + [len(v) for _, v, _ in MS])
    all_f, all_v = np.concatenate([f + a for (_, _, f), a in zip(MS, first_)]), np.concatenate([v for _, v, _ in MS])
    # those of the head get a patch of their own in the unused part of the picture, so that they can be painted like the rest
    uv_, TX, roomed = flat_uv.room(np.concatenate(uvs), all_v, all_f, TX, np.concatenate(reg)[all_f].all(1))
    uvs = np.split(uv_, first_[1:-1])
    rep["triangles_given_room"] = roomed
    painted = painted or roomed > 0
    # what is still without room shares its pixels with others from anywhere on the body: it is never painted
    flat_ = np.split(flat_uv.pressed_ones(np.concatenate(uvs), all_v, all_f, TX.shape), np.cumsum([len(f) for _, _, f in MS])[:-1])
    uv_, glints = flat_uv.move(np.concatenate(uvs), all_v, all_f, TX)
    uvs = np.split(uv_, first_[1:-1])
    first_face = np.cumsum([0] + [len(f) for _, _, f in MS])
    sheet = Texels(uv_[all_f] * [tw_, th_], np.concatenate(flat_), tw_, th_)
    uU = np.concatenate([u_[r] for u_, r in zip(uvs, reg)])
    cU = TX[np.clip((uU[:, 1] * th_).astype(int), 0, th_ - 1), np.clip((uU[:, 0] * tw_).astype(int), 0, tw_ - 1)]
    LU = np.c_[cU.sum(1) / 3, cU[:, 0] - cU[:, 1], cU[:, 1] - cU[:, 2]] * [0.6, 1.6, 1.6]
    # an ear that the generator melted into the hair: its hair-coloured lumps are hair
    if EAR.sum() > 100:
        ei = np.flatnonzero(EAR)
        nb = cKDTree(U[ei]).query(U[ei], k=16, workers=8)[1]
        smooth_ear = float(np.median(np.linalg.norm(UN[ei][nb].mean(1), axis=1)))
        core = np.zeros(len(U), bool)
        for n in EF:
            xy, zz = pview(n, U)
            q = np.clip(np.round(xy).astype(int), 0, 1023)
            core |= (edt(EF[n]) > 5 * PX[n])[q[:, 1], q[:, 0]] & EAR
        hc = np.flatnonzero((pr > 0.6) & ~EAR & (de < 0.04))
        if core.sum() > 100 and len(hc) > 100:
            a = cKDTree(LU[core]).query(LU[ei], k=8)[0][:, -1]
            h_ = cKDTree(LU[rng.choice(hc, min(len(hc), int(core.sum())))]).query(LU[ei], k=8)[0][:, -1]
            vote = (h_ < a).astype(float)[nb].mean(1)
        else:
            vote = np.zeros(len(ei))
        rep["ear_smoothness"] = round(smooth_ear, 2)
        if smooth_ear < 0.58:
            k_ = vote > 0.55
            EAR[ei[k_]] = False
            pr[ei[k_]] = 1.0
            rep["ear_lumps_to_hair"] = int(k_.sum())
    for (q_, _, _), r in zip(MS, reg):
        at_ = q_["attributes"]
        Jn = np.concatenate([accessor(d, b, at_[k]).astype(int) for k in ("JOINTS_0", "JOINTS_1") if k in at_], 1)[r]
        Wt = np.concatenate([accessor(d, b, at_[k]).astype("f8") for k in ("WEIGHTS_0", "WEIGHTS_1") if k in at_], 1)[r]
        hw.append(
            np.stack(
                [
                    np.bincount(np.arange(len(Jn)).repeat(Jn.shape[1]), weights=(Wt * (Jn == j)).ravel(), minlength=len(Jn))
                    for j in range(len(d["skins"][0]["joints"]))
                ],
                1,
            )
        )
    BW = np.concatenate(hw)
    BW /= np.maximum(BW.sum(1, keepdims=True), 1e-9)
    hw = BW[:, hj]
    HU = (pr > 0.5) & ~EAR
    if length is None and HU.any():  # long hair has its own rule below
        low_ = U[:, 1] < gv[z["chin_region"]][:, 1].min() - 0.03
        chest_ = low_ & (UN @ AX["front"][:, 2] > 0.5) & (np.abs(U[:, 0] - np.median(gv[sk][:, 0])) < 0.16)
        cloth_ = stains.surely_garment(U, cU, kn, HU, low_, cU[kn & HU & ~low_], cU[chest_ & (U[:, 1] < np.median(U[chest_][:, 1]))])
        rep["garment_beside_the_hair_not_hair"] = int(cloth_.sum())
        pr[cloth_], HU = 0.0, HU & ~cloth_
    if HU.sum() < 500:
        raise portrait_hair.NoHair("The head of the character has no hair where the portraits show it.")
    # generated hair often hangs a little lower than in the portraits: what looks like hair and stands off the skin is hair, also where they show skin
    old = np.zeros(len(U), bool)
    old[oks] = labels.hair[jx[1][oks]]
    chin_y = gv[z["chin_region"]][:, 1].min()
    stain_ = np.zeros(len(U))
    if length is not None:
        colour_ = np.zeros(len(U))
        colour_[oks], stain_[oks] = (x_[jx[1][oks]] for x_ in like_hair(vD["hair"], vD["cloth"], vD["skin"]))
        stain_ = np.minimum(1, 1.5 * fld(stain_, 4.0))
        HU = below_the_chin(U, pr, vw, colour_, fld, chin_y - 0.03, HU) & ~EAR
        rep["garment_in_the_colour_of_the_hair"] = alike(U, pr, vw, colour_, chin_y - 0.03)
        rep["long_hair_below_the_chin"] = int((HU & (U[:, 1] < chin_y - 0.03)).sum())
    gs_ = np.flatnonzero(sk)
    tri_ = gnm.shape(models).triangles
    gn_ = np.zeros_like(gv)
    c_ = np.cross(gv[tri_[:, 1]] - gv[tri_[:, 0]], gv[tri_[:, 2]] - gv[tri_[:, 0]])
    for k in range(3):
        np.add.at(gn_, tri_[:, k], c_)
    j_ = cKDTree(gv[gs_]).query(U, workers=8)[1]
    off_skin = ((U - gv[gs_[j_]]) * unit(gn_[gs_[j_]])).sum(1)
    to_hair_ = cKDTree(U[HU]).query(U, workers=8)[0]
    low = old & ~HU & ~EAR & (off_skin > 0.005) & (to_hair_ < 0.03)
    if length is not None:
        low |= beside_the_face(U, off_skin, to_hair_, chin_y) & ~HU & ~EAR
    low = (fld(low * 1.0, 4.0) > 0.35) & (old | low) & ~EAR & ~HU & (off_skin > 0.003) & (U[:, 1] > chin_y - 0.14)
    if rep.get("garment_in_the_colour_of_the_hair"):
        low &= U[:, 1] > chin_y - 0.03
    if length is not None:  # on its own on the neck it is skin in the shade
        low = hangs_on(U, low, U[HU])
    # what the surface looks like: hair, skin or garment (known by the shoulders)
    shoulders = (ow == 0) & ~HU & ~low & (np.abs(U[:, 0] - np.median(gv[sk][:, 0])) > 0.10) & (U[:, 1] < chin_y - 0.02)
    bare = (ow == 0) & ~HU & ~low & ~EAR & (cKDTree(gv[z["hockey_mask"]]).query(U, workers=8)[0] < 0.004)
    garment = np.zeros(len(U), bool)
    sure = HU & (pr > 0.8)
    # a cap sits a little lower or higher on the model than in the portraits: its rim is no hair, although their hair lies over it
    high = ~EAR & kn & (U[:, 1] > gv[z["eyes"]][:, 1].mean() + 0.03)
    seen_hair = np.concatenate([I[n][m] for n in I if (m := deep_inside(HM[n], PX[n])).any()] or [np.zeros((0, 3))])
    draw = lambda x: x[np.random.default_rng(0).choice(len(x), min(len(x), 4000), replace=False)] if len(x) else x
    worn_ = headwear(LU[high & (pr < 0.2)], draw(LU[bare & (U[:, 1] < gv[z["eyes"]][:, 1].min())]), draw(code(seen_hair)))
    cap = np.zeros(len(U), bool)
    if worn_ is not None:
        cap = ~EAR & (U[:, 1] > gv[z["eyes"]][:, 1].mean()) & worn_(LU)
        seed_ = cap & (pr < 0.2)
        cap &= (cKDTree(U[seed_]).query(U, workers=8)[0] < 0.015) & (fld(cap * 1.0, 4.0) > 0.4)
        # next to it the hair lies flat on the head: the picture on the surface does, a body of hair would stand out under the rim
        cap |= ~EAR & (HU | low | (U[:, 1] > gv[z["eyes"]][:, 1].mean() + 0.02)) & (cKDTree(U[cap]).query(U, workers=8)[0] < 0.012)
        rep["headwear_not_hair"] = int((cap & (HU | low)).sum())
        garment |= cap
        sure &= ~cap
    if min(shoulders.sum(), bare.sum(), sure.sum()) > 500:
        g_ = np.random.default_rng(0)
        d_garment, d_hair, d_skin = (
            distance(LU[g_.choice(np.flatnonzero(m), min(int(m.sum()), 4000), replace=False)], LU) for m in (shoulders, sure, bare)
        )
        # hair-coloured lumps between the lumps that hang lower belong to them, also where they touch the skin
        if low.any():
            more = ~HU & ~low & ~EAR & (ow == 0) & (off_skin > -0.003) & (d_hair < 0.6 * d_skin) & (d_hair < d_garment)
            more &= cKDTree(U[low]).query(U, workers=8)[0] < 0.015
            low |= (fld((more | low) * 1.0, 4.0) > 0.35) & more
        # a collar that stands higher on the model than in the portraits is no hair, whatever they show behind it
        cloth = (ow == 0) & (d_garment < 0.5 * d_hair) & (d_garment < d_skin)
        base = cloth & ~HU & (U[:, 1] < chin_y + 0.03)
        if base.any():
            collar_ = cloth & (cKDTree(U[base]).query(U, workers=8)[0] < 0.015) & (fld(cloth * 1.0, 4.0) > 0.4)
            rep["garment_not_hair"] = int((collar_ & (HU | low)).sum())
            garment |= collar_
    # a flat lump of hair on the forehead goes down onto the head
    lump = hairline.forehead_lumps(U, low & ~garment, off_skin, pr, gv[z["eyes"]][:, 1].mean()) if length is None else np.zeros(len(U), bool)
    rep["lumps_on_the_forehead_pressed"] = int(lump.sum())
    if lump.any():
        low &= ~lump
        push = np.maximum(off_skin - 0.0003, 0) * sm((fld(lump * 1.0, 3.0) - 0.15) / 0.35) * ~HU * ~EAR
        push = np.where(HU & ~EAR & ~garment, hairline.slope(cKDTree(U[lump]).query(U, workers=8)[0], off_skin), push)
        out_ = unit(gn_[gs_[j_]])
        U = U - out_ * push[:, None]
        UN = np.where(push[:, None] > 0.0005, out_, UN)
        off_skin = off_skin - push
        parts_ = np.split(U, np.cumsum([int(r.sum()) for r in reg])[:-1])
        for k, r in enumerate(reg):
            v = MS[k][1].copy()
            v[r] = parts_[k]
            MS[k] = (MS[k][0], v, MS[k][2])
        all_v = np.concatenate([v for _, v, _ in MS])
    HU &= ~garment
    low &= ~garment
    HU |= low
    rep["hair_below_the_photographed_edge"] = int(low.sum())
    # a lone spot of hair in the middle of bare skin is skin: it would be left out when the skin is painted
    lone = HU & ~low & (fld(HU * 1.0, 8.0) < 0.25)
    rep["lone_spots_of_hair_on_the_skin"] = int(lone.sum())
    HU &= ~lone
    # a small spot in the middle of the hair is hair too
    isl = ~HU & ~EAR & ~garment & (fld(HU * 1.0, 8.0) > 0.8)
    HU |= isl
    rep["spots_in_the_hair"] = int(isl.sum())
    rep["hair_not_on_head_bone"] = int((HU & (hw <= 0.6)).sum())
    rep["ear_vertices_protected"] = int(EAR.sum())
    off = np.cumsum([0] + [r.sum() for r in reg])
    HV = []
    for k, ((_, v, _), r) in enumerate(zip(MS, reg)):
        x = np.zeros(len(v), bool)
        x[r] = HU[off[k] : off[k + 1]]
        HV.append(x)
    hp = U[HU]
    SKN = ~HU & ~EAR
    np_ = U[SKN]
    TN = cKDTree(np_)
    DN = TN.query(hp, workers=8)[0]
    gone = HU.copy()
    gone[HU] = DN > 0
    HR = []
    for k, ((_, v, _), r) in enumerate(zip(MS, reg)):
        x = np.zeros(len(v), bool)
        x[r] = gone[off[k] : off[k + 1]]
        HR.append(x)
    say("hair on the surface", HU.sum(), "of", len(HU))
    # height of the ear in the side views, and how far from the ear's outline every pixel is (mm, inside negative)
    ZE = {}
    OE = {}
    ear_height = {}
    for n in ("right", "left"):
        if n not in EF or not EAR.any():
            continue
        zb = np.full((1024, 1024), -9.0)
        mid_ = np.median(pview(n, gv[sk])[1])
        for k, ((_, v, f), r) in enumerate(zip(MS, reg)):
            x = np.zeros(len(v), bool)
            x[r] = EAR[off[k] : off[k + 1]]
            g_f = f[x[f].all(1)]
            xy, zz = pview(n, v)
            g_f = g_f[(zz[g_f] > mid_).all(1)]
            if len(g_f):
                fd, fb = raster(xy[g_f], zz[g_f], 1024, 1024)
                k_ = fd >= 0
                zb[k_] = np.maximum(zb[k_], (zz[g_f[fd[k_]]] * fb[k_]).sum(1))
        ear_height[n] = zb.copy()
        # hair may cover part of the ear: the outline only counts where the model really has ear surface
        e_ = lambda mm: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(mm * PX[n]) * 2 + 1,) * 2)
        k_ = ((zb > -9) & EF[n]).astype("u1")
        k_ = cv2.morphologyEx(cv2.morphologyEx(k_, cv2.MORPH_CLOSE, e_(2.0)), cv2.MORPH_OPEN, e_(1.5))
        cc_, lb_, st_, _ = cv2.connectedComponentsWithStats(k_)
        if cc_ > 1:
            k_ = (lb_ == 1 + int(np.argmax(st_[1:, 4]))).astype("u1")
            cs_ = cv2.findContours(k_, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
            k_ = cv2.drawContours(np.zeros_like(k_), cs_, -1, 1, -1)
            k_ = (cv2.dilate(k_, e_(1.0)) > 0) & EF[n]
            rep["ear_visible_part_" + n] = round(float(k_.sum() / max(EF[n].sum(), 1)), 2)
            EF[n] = k_
        k_ = (zb > -9) & EF[n]
        if k_.sum() < 200:
            continue
        s_ = int(1.2 * PX[n]) * 2 + 1
        zz = cv2.dilate(zb.astype("f4"), np.ones((s_, s_)))
        k_ = (zz > -9) & EF[n]
        ix = edt(~k_, return_distances=False, return_indices=True)
        ZE[n] = cv2.GaussianBlur(zz[ix[0], ix[1]], (0, 0), 1.0 * PX[n])
        OE[n] = (edt(~EF[n]) - edt(EF[n])) / PX[n]
        k_ = (zb > -9) & EF[n]
        ix = edt(~k_, return_distances=False, return_indices=True)
        lo_ = cv2.erode(zb[ix[0], ix[1]].astype("f4"), np.ones((s_, s_)))
        k_ = sm((-OE[n] - 1) / 1.0)
        ZE[n] = ZE[n] * (1 - k_) + lo_ * k_

    def in_ear(X, N=None):
        """how deep inside the outline of an ear a point lies (mm, negative = outside), seen from the side"""
        r = np.full(len(X), -99.0)
        for n in ZE:
            xy, zz = pview(n, X)
            q = np.clip(np.round(xy).astype(int), 0, 1023)
            o_ = -OE[n][q[:, 1], q[:, 0]]
            o_[zz < ZE[n][q[:, 1], q[:, 0]] - 0.035 / S0] = -99
            if N is not None:
                o_[N @ AX[n][:, 2] < 0.15] = -99
            r = np.maximum(r, o_)
        return r

    def under_ear(X, over=0.0):
        """hair next to an ear gets thinner towards its outline and goes under it"""
        X = X.copy()
        mm = np.zeros(len(X))
        for n in ZE:
            xy, zz = pview(n, X)
            q = np.clip(np.round(xy).astype(int), 0, 1023)
            o_ = OE[n][q[:, 1], q[:, 0]]
            L_ = ZE[n][q[:, 1], q[:, 0]] + (-1.0 + 1.2 * np.maximum(o_ + over, 0)) / 1000 / S0
            ex = ear_paint.pressed((zz - L_) * S0 * 1000, o_) / 1000
            X -= ex[:, None] * AX[n][:, 2]
            mm = np.maximum(mm, ex)
        return X, mm

    # --- what the hair is like: strand direction and coherence (structure tensor), outline fuzz
    TH = {}
    CO = {}
    fz = []
    cl = []
    for n in I:
        g = cv2.cvtColor(I[n], cv2.COLOR_RGB2GRAY)
        g = np.log(g + 0.04)
        w = HM[n].astype("f4")
        g = np.where(HM[n], g, (cv2.GaussianBlur(g * w, (0, 0), 6) / np.maximum(cv2.GaussianBlur(w, (0, 0), 6), 1e-3)))
        gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
        B = lambda x: cv2.GaussianBlur(x * w, (0, 0), 5)
        xx, yy, xy = B(gx * gx), B(gy * gy), B(gx * gy)
        TH[n] = 0.5 * np.arctan2(2 * xy, xx - yy) + np.pi / 2
        CO[n] = np.sqrt((xx - yy) ** 2 + 4 * xy**2) / np.maximum(xx + yy, 1e-6)
        if n not in hairy:
            continue
        cl.append(np.median(CO[n][HM[n]]))
        fg = ~BG[n]
        s = cv2.GaussianBlur(fg.astype("f4"), (0, 0), 4 * PX[n]) > 0.5
        e = cv2.morphologyEx(s.astype("u1"), cv2.MORPH_GRADIENT, np.ones((3, 3))) > 0
        e &= cv2.dilate(HM[n].astype("u1"), np.ones((9, 9))) > 0
        dd = cv2.distanceTransform((~s).astype("u1"), cv2.DIST_L2, 5)
        o_ = fg & ~s & (cv2.dilate(HM[n].astype("u1"), np.ones((25, 25))) > 0)
        fz.append(np.percentile(dd[o_], 80) / PX[n] if o_.sum() > 50 else 0.3)
    curl = float(np.clip((0.62 - np.median(cl)) / 0.35, 0, 1))
    fuzz = float(np.clip(np.median(fz), 0.4, 8))
    rep.update(coherence=np.round(cl, 2).tolist(), curliness=round(curl, 2), outline_fuzz_mm=np.round(fz, 2).tolist())
    say(rep)
    # --- smooth hair body: generated lumps closed to a solid with the skull, then smoothed
    h = 0.0015
    lo = np.minimum(hp.min(0), gv[sk].min(0)) - 0.02
    lo[1] = hp[:, 1].min() - 0.02
    hi = np.maximum(hp.max(0), gv[sk].max(0)) + 0.02
    sh = tuple(np.ceil((hi - lo) / h).astype(int))
    say("grid", sh)

    def vox(X):
        o = np.zeros(sh, bool)
        q = np.round((X - lo) / h).astype(int)
        k = ((q >= 0) & (q < sh)).all(1)
        o[tuple(q[k].T)] = True
        return o

    GF = gnm.shape(models).triangles
    GF = GF[sk[GF].all(1)]

    def surf(v, f, n=4):
        r = rng.random((n, len(f), 3))
        r /= r.sum(-1, keepdims=True)
        return np.concatenate([(v[f] * r[i][..., None]).sum(1) for i in range(n)])

    hs = np.concatenate([hp] + [surf(v, f[x[f].all(1)], 3) for (_, v, f), x in zip(MS, HV)])
    oh = vox(hs)
    eg = np.zeros(len(gv), bool)
    eg[z["ears"]] = True
    se = sk & ~eg if sk.dtype == bool else np.setdiff1d(sk, np.flatnonzero(eg))
    GE = GF[~eg[GF].any(1)]
    rim = []
    mx_ = eg[GF].any(1) & ~eg[GF].all(1)
    rg = np.setdiff1d(np.unique(GF[mx_]), np.flatnonzero(eg))
    sx = gv[rg][:, 0] > np.median(gv[sk][:, 0])
    for s_ in (sx, ~sx):
        r_ = gv[rg[s_]]
        i_ = rng.integers(0, len(r_), (3, 120000))
        u_ = rng.dirichlet((1, 1, 1), 120000)
        rim.append((r_[i_] * u_.T[..., None]).sum(0))
    rep["ear_gap_rim_points"] = [int(sx.sum()), int((~sx).sum())]
    os_ = vox(np.concatenate([gv[se], surf(gv, GE, 30)] + rim))
    Rc = 0.009 / h
    c = edt(~(oh | os_)) <= Rc
    if length is not None:  # long hair is a sheet on the shoulders, the chest and the back: there the character itself is the inside
        c |= edt(~vox(np.concatenate([surf(v, f, 4) for _, v, f in MS]))) <= Rc
        c[0], c[-1] = binary_fill_holes(c[0]), binary_fill_holes(c[-1])  # the arms, cut off at the sides
    for j in range(sh[1]):
        c[:, j] = binary_fill_holes(c[:, j])
    c = edt(c) > Rc
    sd = (edt(~c) - edt(c)).astype("f4") * h * 1000
    sd = gaussian_filter(sd, 0.0035 / h)
    rep["solid_share_filled"] = round(float(c.mean()), 3)
    rep["head_slices_filled"] = round(
        float(
            np.mean(
                [
                    c[:, int((y_ - lo[1]) / h)][int((np.median(gv[sk][:, 0]) - lo[0]) / h), int((np.median(gv[sk][:, 2]) - lo[2]) / h)]
                    for y_ in np.linspace(np.percentile(gv[eg][:, 1], 10), top - 0.03, 20)
                ]
            )
        ),
        2,
    )
    say("solid done", c.mean().round(3), "slices filled", rep["head_slices_filled"])

    def nets(sd, level):
        q = sd - level
        i = q < 0
        n = np.zeros(tuple(np.array(sd.shape) - 1), "i1")
        P = np.zeros(n.shape + (3,), "f4")
        C = np.zeros(n.shape, "f4")
        cor = [(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)]
        sl = lambda c: tuple(slice(k, k + s) for k, s in zip(c, n.shape))
        for a in cor:
            n += i[sl(a)]
        for a in cor:
            for ax in range(3):
                if a[ax]:
                    continue
                e = list(a)
                e[ax] = 1
                qa, qb = q[sl(a)], q[sl(tuple(e))]
                m = (qa < 0) != (qb < 0)
                t = np.where(m, qa / np.where(m, qa - qb, 1), 0)
                C += m
                for k in range(3):
                    P[..., k] += m * (a[k] + (t if k == ax else 0))
        act = (n > 0) & (n < 8)
        idx = np.full(n.shape, -1)
        idx[act] = np.arange(act.sum())
        vv = np.argwhere(act) + P[act] / C[act][:, None]
        Q = []
        for ax in range(3):
            u, w = [(1, 2), (2, 0), (0, 1)][ax]
            s = [slice(1, -1)] * 3
            s[ax] = slice(0, -1)
            e = np.argwhere(np.diff(i.astype("i1"), axis=ax)[tuple(s[k] if k != ax else slice(None) for k in range(3))] != 0)
            off = np.ones(3, int)
            off[ax] = 0
            e = e + off
            f = lambda du, dw: idx[tuple((e + [(-du if k == u else -dw if k == w else 0) for k in range(3)]).T)]
            q4 = np.stack((f(1, 1), f(0, 1), f(0, 0), f(1, 0)), 1)
            flip = i[tuple(e.T)]
            q4[~flip] = q4[~flip][:, ::-1]
            Q.append(q4)
        return vv, np.concatenate(Q)

    lvl = -float(np.clip(0.35 * fuzz, 0.3, 2.0))
    sv, sq = nets(sd, lvl)
    sq = sq[(sq >= 0).all(1)]
    sv = lo + sv * h
    gr = np.stack(np.gradient(sd), -1)
    sN = unit(np.stack([map_coordinates(gr[..., k], ((sv - lo) / h).T, order=1) for k in range(3)], 1))
    # keep the part under real hair; its edge goes a little under the skin around it
    hh = gaussian_filter(oh.astype("f4"), 2.5)
    oo = gaussian_filter(
        vox(
            np.concatenate(
                [np_]
                + [
                    accessor(d, b, q["attributes"]["POSITION"]).astype("f8")
                    for m_ in d["meshes"]
                    if m_.get("name") == "gnm_face"
                    for q in m_["primitives"][1:2]
                ]
            )
        ).astype("f4"),
        2.5,
    )
    kf = map_coordinates(hh / (hh + oo + 1e-4), ((sv - lo) / h).T, order=1)
    dh = cKDTree(hp).query(sv, workers=8)[0]
    # the portraits decide here too: no hair body where they show skin or an ear
    NO_SKIN = {n: hairline.sure_hair(I[n], HM[n], BG[n], PX[n]) | ~HM[n] for n in I}
    a_ = np.zeros(len(sv))
    b_ = np.zeros(len(sv))
    for n in I:
        xy, zz = pview(n, sv)
        zb = np.full((1024, 1024), -9.0)
        q = np.clip(np.round(xy).astype(int), 0, 1023)
        np.maximum.at(zb, (q[:, 1], q[:, 0]), zz)
        zb = cv2.dilate(zb.astype("f4"), np.ones((5, 5)))
        s = zz > zb[q[:, 1], q[:, 0]] - 0.006 / S0
        w = s * sm((sN @ AX[n][:, 2] - 0.05) / 0.5) * (~BG[n][q[:, 1], q[:, 0]])
        a_ += w * cv2.GaussianBlur((HMF[n] & NO_SKIN[n]).astype("f4"), (0, 0), 2)[q[:, 1], q[:, 0]]
        b_ += w
    pm = np.where(b_ > 0.05, a_ / np.maximum(b_, 1e-6), 1.0)
    if low.any():
        pm = np.maximum(pm, 1 - sm((cKDTree(U[low]).query(sv, workers=8)[0] - 0.002) / 0.004))
    shown_ = pm
    if length is not None:
        pm = covers(sv, pm, dh, chin_y)
    ds = TN.query(sv, workers=8)[0]
    if garment.any():
        clear = sm(0.5 + (cKDTree(U[garment]).query(sv, workers=8)[0] - dh) / 0.006)
    fr_ = ds / (ds + dh + 1e-9)
    far_ = sm((np.minimum(dh, ds) - 0.002) / 0.004)
    kf = kf * (1 - far_) + sm((fr_ - 0.4) / 0.2) * far_
    kf = np.maximum(kf * sm((pm - 0.15) / 0.4), sm((shown_ - 0.7) / 0.2) * sm((b_ - 0.15) / 0.25))
    if garment.any():
        kf *= clear
    kv = (dh < 0.008) | ((dh < 0.025) & (ds > 1.5 * dh)) | ((dh < 0.025) & (pm > 0.3) & (b_ > 0.15))
    ie = in_ear(sv, sN)
    kv |= ie > 0.5
    kf0 = kf.copy()
    kf = np.where(ie > -99, kf * (1 - sm((ie - 0.3) / 1.2)), kf)

    def taken(stay):
        """without the faces that must go; long hair keeps those that would only leave a small hole in the sheet of hair below the chin"""
        if length is not None:
            holes_ = small_holes(sq, sv, stay) & (sv[sq][:, :, 1].max(1) < chin_y)
            for x_ in (kf, kf0):
                x_[sq[holes_]] = np.maximum(x_[sq[holes_]], 0.9)
            rep["holes_in_long_hair_closed"] = rep.get("holes_in_long_hair_closed", 0) + int(holes_.sum())
            stay = stay | holes_
        return sq[stay]

    sq = taken(kv[sq].all(1))
    u, sq = np.unique(sq, return_inverse=True)
    sq = sq.reshape(-1, 4)
    sv, sN, kf, ds, kf0 = sv[u], sN[u], kf[u], ds[u], kf0[u]
    E = np.concatenate([sq[:, [k, (k + 1) % 4]] for k in range(4)])
    cc = connected_components(coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), shape=(len(sv),) * 2), directed=False)[1]
    big = np.bincount(cc).argmax()
    sq = sq[cc[sq[:, 0]] == big]
    u, sq = np.unique(sq, return_inverse=True)
    sq = sq.reshape(-1, 4)
    sv, sN, kf, ds, kf0 = sv[u], sN[u], kf[u], ds[u], kf0[u]
    # where the hair hangs clear of the skin its edge follows a smooth line, not single drips
    E = np.concatenate([sq[:, [k, (k + 1) % 4]] for k in range(4)])
    AD = coo_matrix((np.ones(2 * len(E)), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), shape=(len(sv),) * 2).tocsr()
    dg = np.maximum(np.asarray(AD.sum(1)), 1).ravel()
    ks = kf.copy()
    for _ in range(12):
        ks = 0.5 * ks + 0.5 * (AD @ ks) / dg
    # and the edge that goes under the skin ends a few millimetres after the last hair, or it would come through further down
    rim = kf > 0.2
    for _ in range(3):
        rim |= AD @ rim > 0
    back = in_ear(sv, sN) > -4.0  # the part behind an ear stays: it closes the ear canal
    sq = taken(~(((ks < 0.35) & (ds > 0.008) | ~rim) & ~back)[sq].any(1))
    u, sq = np.unique(sq, return_inverse=True)
    sq = sq.reshape(-1, 4)
    sv, sN, kf, ds, kf0 = sv[u], sN[u], kf[u], ds[u], kf0[u]
    # crumbs of the generated hair go where the new face lies behind them
    face_parts = [q for m_ in d["meshes"] if m_.get("name") == "gnm_face" for q in m_["primitives"] if q.get("material") != 0]
    photo_face, face_normals = (
        np.concatenate([np.zeros((0, 3))] + [accessor(d, b, q["attributes"][k]).astype("f8") for q in face_parts]) for k in ("POSITION", "NORMAL")
    )
    # without its hem, which lies under the old skin
    open_ = cKDTree(gv[z["hockey_mask"]]).query(photo_face, workers=8)[0] < 0.004
    face_front, face_out = photo_face[open_], face_normals[open_]
    face_colour = np.concatenate([np.zeros((0, 3))] + [vertex_colours(d, b, q) for q in face_parts])[open_]
    piece = hairline.crumbs(sv, sq, kf)
    crumb_u = np.zeros(len(U), bool)
    crumb_v = np.zeros(len(sv), bool)
    for k in np.unique(piece[piece >= 0]) if len(face_front) else ():
        if np.median(cKDTree(face_front).query(sv[piece == k], workers=8)[0]) < 0.012:
            rest = sv[(kf > 0.7) & (piece < 0)]
            crumb_v |= hairline.around(sv, sv[piece == k], rest)
            crumb_u |= hairline.around(U, sv[piece == k], rest) & HU
    rep["hair_crumbs_removed"] = [int(crumb_v.sum()), int(crumb_u.sum())]
    # the hair body stays whole: there it goes under the skin like at its rim
    kf[crumb_v] = kf0[crumb_v] = 0
    NU = UN[SKN]
    _, jn = TN.query(sv, workers=8)
    nn = NU[jn]
    hs_ = ((sv - np_[jn]) * nn).sum(1)
    mv = (
        -nn * (np.maximum(hs_ + 0.0015, 0) * (1 - sm((kf - 0.2) / 0.4)) * (hs_ < 0.012))[:, None]
        - sN * ((1 - sm((kf - 0.25) / 0.35)) * 0.0022)[:, None]
    )
    E = np.concatenate([sq[:, [k, (k + 1) % 4]] for k in range(4)])
    AD = coo_matrix((np.ones(2 * len(E)), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), shape=(len(sv),) * 2).tocsr()
    dg = np.maximum(np.asarray(AD.sum(1)), 1)
    for _ in range(6):
        mv = 0.5 * mv + 0.5 * (AD @ mv) / dg
    sv = sv + mv
    # an edge that shows, a fringe or hair beside the cheek, is a smooth line and not a saw; where it goes under the skin it stays
    sv = calm_edge(sv, sq, (hs_ > 0.001) | (ds > 0.006))
    if crumb_v.any():
        j_ = cKDTree(face_front).query(sv[crumb_v], workers=8)[1]
        up_ = ((sv[crumb_v] - face_front[j_]) * face_out[j_]).sum(1)
        sv[crumb_v] -= face_out[j_] * np.maximum(up_ + 0.002, 0)[:, None]
    if len(face_front):
        # so does hair that lies level with the face
        j_ = cKDTree(face_front).query(sv, workers=8)[1]
        way = sv - face_front[j_]
        up_ = (way * face_out[j_]).sum(1)
        over = (np.linalg.norm(way - up_[:, None] * face_out[j_], axis=1) < 0.003) & (np.abs(up_) < 0.006)
        depth = np.where(over, hairline.sink(up_), 0)
        sv = sv - face_out[j_] * depth[:, None]
        kf = np.where(depth > 0, np.minimum(kf, 0.2), kf)
        rep["hair_level_with_the_face_sunk"] = int((depth > 0).sum())
    sv, mm_ = under_ear(sv)
    # where that leaves the hair level with the skin it goes under the skin
    d_, j_ = TN.query(sv, workers=8)
    h_ = ((sv - np_[j_]) * NU[j_]).sum(1)
    k_ = (mm_ > 0.0002) & (d_ < 0.008) & (h_ < 0.0012) & (h_ > -0.0015)
    sv = sv - NU[j_] * ((h_ + 0.0015) * k_)[:, None]
    kf = np.where(k_, np.minimum(kf, 0.2), kf)
    # a laugh must not push the skin through the hair that lies on it
    up_ = np.zeros(len(sv))
    lift = np.zeros_like(sv)
    calmed = None
    moving = moving_skin(d, b)
    if moving and (kf > 0.6).any():
        get = lambda k: [accessor(d, b, q["attributes"][k]).astype("f8") for q in moving[0]]
        xs_, ns_ = get("POSITION"), get("NORMAL")
        parts = np.cumsum([len(x) for x in xs_])[:-1]
        hidden = cover(np.concatenate(xs_), sv[kf > 0.6])
        hidden = 1 - (1 - hidden) * (1 - hairline_holds(np.concatenate(xs_), sv[kf > 0.6], gv[z["eyes"]][:, 1].mean()))
        out_ = np.concatenate(
            [reach(moving[1], np.stack([accessor(d, b, t["POSITION"]) for t in q["targets"]]), n) for q, n in zip(moving[0], ns_)]
        )
        calmed = np.split(hidden, parts)
        up_, way = raise_hair(sv, kf, lambda x: (AD @ x) / dg.ravel(), np.concatenate(xs_), unit(np.concatenate(ns_)), out_ * (1 - hidden))
        lift = way * up_[:, None]
        sv = sv + lift
        rep["skin_reach_mm"] = round(float(out_[hidden > 0.5].max(initial=0) * 1000), 1)
        rep["hair_lifted_vertices"] = int((up_ > 0.0002).sum())
        rep["hair_lifted_mm_max"] = round(float(up_.max() * 1000), 1)
    if len(face_front):  # last, because the lift brings some through
        sv, chip = hairline.under_face(sv, sq, face_front, face_out)
        kf = np.where(chip, np.minimum(kf, 0.2), kf)
        rep["hair_spots_pressed_under_the_face"] = int(chip.sum())
    ie = in_ear(sv, sN)
    rep["ear_backing_vertices"] = int((ie > 3).sum())
    t_ = np.cross(sv[sq[:, 2]] - sv[sq[:, 0]], sv[sq[:, 3]] - sv[sq[:, 1]])
    gN = np.stack([np.bincount(sq.ravel(), weights=np.repeat(t_[:, k], 4), minlength=len(sv)) for k in range(3)], 1)
    gN = unit(gN)
    gN *= np.sign((gN * sN).sum(1).mean())
    gN = unit(gN + (AD @ gN) / dg)
    m_ = np.maximum(sm(mm_ / 0.001), sm(up_ / 0.001))[:, None]
    sN = unit(sN * (1 - m_) + gN * m_)
    rep["pressed_under_ear_vertices"] = int((mm_ > 0.0002).sum())
    say("hair body", len(sv), "vertices", len(sq), "quads")
    # --- photograph on the hair body
    FILL = {}
    OPEN = {}
    LOCK = {}  # for hair that stands off the skin: without the places where the skin colours thin hair
    SURE = {}
    # the white background shines through the curls near the outline: there nothing may be lighter than the hair further in
    HZ = {}
    chin_row = {n: pview(n, gv[gv[:, 1] == chin_y][:1])[0][0, 1] for n in I}
    for n in I:
        HZ[n] = hairline.shines_through(I[n] @ np.array([0.3, 0.59, 0.11], "f4"), HM[n], BG[n], PX[n], chin=chin_row[n])
    rep["background_in_the_hair"] = {n: round(float(HZ[n].sum() / max(HM[n].sum(), 1)), 3) for n in I}
    for n in I:
        m = (cv2.erode(HM[n].astype("u1"), np.ones((3, 3))) > 0) & ~HZ[n]
        sure_ = SURE[n] = m & NO_SKIN[n]
        thin_ = hairline.thin(I[n], HM[n], BG[n], PX[n], chin=chin_row[n] if length is not None else None)
        rep.setdefault("skin_in_the_hair_mask_mm2", {})[n] = round(float((m & ~sure_).sum() / PX[n] ** 2), 1)
        white_ = BG[n] | EM[n] | hairline.as_white_as(I[n] @ np.array([0.3, 0.59, 0.11], "f4"), BG[n])
        nr = (edt(~HM[n]) < PX[n] * 5) & ~HZ[n] & ~cv2.dilate(white_.astype("u1"), np.ones((9, 9))).astype(bool)
        far = edt(~BG[n]) < np.clip(1.2 * fuzz * PX[n], 3, 9)
        for D_, m in ((FILL, sure_ & ~far), (OPEN, (m & ~far) | nr), (LOCK, sure_ & ~far & ~thin_)):
            j = edt(~m, return_distances=False, return_indices=True)
            r = np.random.default_rng(1).integers(-14, 15, (2, 1024, 1024))
            y, x = np.clip(j[0] + np.where(m, 0, r[0]), 0, 1023), np.clip(j[1] + np.where(m, 0, r[1]), 0, 1023)
            y, x = np.where(m[y, x], y, j[0]), np.where(m[y, x], x, j[1])
            # outside its edge the hair goes on as its own mirror image, where that is hair
            v_, u_ = np.mgrid[:1024, :1024]
            v_, u_ = np.clip(2 * j[0] - v_, 0, 1023), np.clip(2 * j[1] - u_, 0, 1023)
            y, x = np.where(m[v_, u_], v_, y), np.where(m[v_, u_], u_, x)
            if D_ is LOCK and not thin_.any():
                D_[n] = FILL[n]
                continue
            D_[n] = np.where(m[..., None], I[n], I[n][y, x])

    # the openings that the generator left in the ears get a floor
    floor_p, floor_q, floor_n = [np.zeros((0, 3))], [np.zeros((0, 4), int)], [np.zeros((0, 3))]
    for n in ZE:
        xy, height, quads = ear_paint.floor(ear_height[n], OE[n], PX[n], S0 * 1000)
        floor_q.append(quads + sum(len(x) for x in floor_p))
        floor_p.append(from_view(n, xy, height))
        floor_n.append(np.broadcast_to(AX[n][:, 2], (len(xy), 3)))
        rep["ear_openings_closed_mm2_" + n] = round(float(len(quads) * (max(int(round(0.5 * PX[n])), 1) / PX[n]) ** 2), 1)
    floor_p, floor_q, floor_n = np.concatenate(floor_p), np.concatenate(floor_q), np.concatenate(floor_n)
    floor_n = ear_paint.facing_like(floor_p, floor_n, U[EAR], UN[EAR])

    def bil(im, xy):
        return (
            cv2.remap(im, xy[None, :, 0].astype("f4"), xy[None, :, 1].astype("f4"), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)[0]
            if len(xy) < 32000
            else np.concatenate([bil(im, x) for x in np.array_split(xy, len(xy) // 30000 + 1)])
        )

    def near(im, xy):
        q = np.clip(np.round(xy).astype(int), 0, 1023)
        return im[q[:, 1], q[:, 0]]

    def weights(P, N):
        w = np.stack(
            [sm(((N @ AX[n][:, 2]) - 0.12) / 0.5) ** 2 * (1.0 if n == "front" else 1.0) + 1e-4 * np.maximum(N @ AX[n][:, 2] + 1, 0) for n in I], 1
        )
        return w / w.sum(1, keepdims=True)

    def colour(P, N, op, off=0.0):
        """op: share that lies on the skin and shows it; off: share that stands off the skin"""
        w = weights(P, N)
        if len(face_front) and "front" in I:
            w = hairline.front_first(w, list(I).index("front"), cKDTree(face_front).query(P, workers=8)[0])
        w = w**3
        w /= w.sum(1, keepdims=True)
        C = 0
        for k, n in enumerate(I):
            q = pview(n, P)[0]
            C = C + np.clip((bil(FILL[n], q) * (1 - off) + bil(LOCK[n], q) * off) * (1 - op) + bil(OPEN[n], q) * op, 0, 1) * w[:, k : k + 1]
        return np.clip(C, 0, 1)

    K = 6
    nq = len(sq)
    nf = len(floor_q)
    side = int(np.ceil(np.sqrt(nq + nf)))
    TW = side * K
    gi = np.arange(K) / (K - 1)
    a_, b_ = np.meshgrid(gi, gi)
    bw = np.stack(((1 - a_) * (1 - b_), a_ * (1 - b_), a_ * b_, (1 - a_) * b_), -1).reshape(-1, 4)
    P = (sv[sq][:, None] * bw[None, ..., None]).sum(2).reshape(-1, 3)
    faces_ = hairline.broad(sN, lambda x: (AD @ x) / dg)
    N = unit((faces_[sq][:, None] * bw[None, ..., None]).sum(2).reshape(-1, 3))
    j_ = TN.query(sv, workers=8)[1]
    up_ = ((sv - lift - np_[j_]) * NU[j_]).sum(1)  # hair that was only raised to make room for a laugh still lies on the skin
    op_ = (1 - sm((ds - 0.002) / 0.004)) * hairline.skin_shines_through(up_)
    to_low = cKDTree(U[low]).query(sv, workers=8)[0] if low.any() else np.full(len(sv), 1.0)
    off_ = hairline.stands_clear(up_, to_low)[sq]
    op_ *= sm((to_low - 0.002) / 0.004)  # hair below the photographed edge: the portraits show skin there
    eyes_y = gv[z["eyes"]][:, 1].mean()
    if length is not None:
        op_ *= 1 - falls(sv[:, 1] - eyes_y)
        off_ = np.maximum(off_, falls(sv[:, 1] - eyes_y)[sq])
    op_ = op_[sq]
    C = colour(P, N, (op_[:, None] * bw[None]).sum(2).reshape(-1, 1), (off_[:, None] * bw[None]).sum(2).reshape(-1, 1)).reshape(nq, K, K, 3)
    if ZE:
        et = np.median(np.concatenate([I[n][edt(EM[n]) > 2 * PX[n]] for n in ZE]), 0) * 0.45
        k_ = np.maximum(sm((ie - 0.3) / 1.2), (1 - sm(kf / 0.2)) * (in_ear(sv) > -8))  # also next to it, where the body carries no hair
        k_ = np.r_[k_[sq].max(1), np.ones(nf)]
        here = np.flatnonzero(k_ > 0)
        P_ = (np.concatenate((sv[sq], floor_p[floor_q]))[here][:, None] * bw[None, ..., None]).sum(2).reshape(-1, 3)
        C = np.concatenate((C, np.zeros((nf, K, K, 3), C.dtype)))
        behind = np.broadcast_to(np.clip(et, 0, 1), P_.shape).copy()
        for n in ZE:
            xy, zz = pview(n, P_)
            side_ = zz > np.median(pview(n, gv[sk])[1])
            o_ = bil(OE[n].astype("f4"), xy[side_])
            there = ear_paint.stretch(*EL[n])(xy[side_], o_)
            photo_ = np.clip(bil(cv2.GaussianBlur(I[n], (0, 0), PX[n]), there), 0, 1)
            behind[side_] = ear_paint.behind(photo_, o_, bil((edt(~HM[n]) / PX[n]).astype("f4"), there), np.clip(et, 0, 1))
        w_ = k_[here][:, None, None, None]
        in_openings = here, P_, C[here].copy(), w_  # painted again in the tone of the ear, once that is known
        C[here] = C[here] * (1 - w_) + behind.reshape(-1, K, K, 3) * w_
    AT = np.zeros((TW, TW, 3), "f4")
    r, cq = np.divmod(np.arange(len(C)), side)
    for y in range(K):
        for x in range(K):
            AT[r * K + y, cq * K + x] = C[:, y, x]
    qu = np.stack([np.stack((cq * K + x + 0.5, r * K + y + 0.5), 1) for x, y in ((0, 0), (K - 1, 0), (K - 1, K - 1), (0, K - 1))], 1) / TW
    say("photo on the hair body, texture", TW)
    # --- the outline of the portraits, then the locks of the photograph as relief; what lies under the hair is still found by the smooth body
    room_ = np.maximum(((sv - np_[j_]) * NU[j_]).sum(1), 0)
    ds_ = np.minimum(ds, np.maximum(-ie / 1000, 0)) if ZE else ds
    free_ = sm((kf - 0.6) / 0.3) * sm((ds_ - 0.006) / 0.02)
    if length is not None:  # below the chin the outline of the figure is not that of the hair alone
        free_ = free_ * sm((sv[:, 1] - chin_y) / 0.02)
    out_ = relief.to_outline(sv, sN, [(lambda X, n=n: pview(n, X)[0], sN @ AX[n][:, 2], BG[n], PX[n]) for n in hairy])
    out_ = np.maximum(out_ * free_, -0.5 * room_)
    rep["to_the_outline_mm"] = np.round(np.percentile(out_[free_ > 0.5], [1, 50, 99]) * 1000, 1).tolist() if (free_ > 0.5).any() else []
    waves_ = {n: relief.waves(~BG[n], HM[n], PX[n]) for n in hairy}
    depth_ = min(float(np.median(list(waves_.values()))), relief.MOST) / 1000
    rep["outline_waves_mm"] = {n: round(x, 1) for n, x in waves_.items()}
    HL = {n: relief.heights(I[n], SURE[n], PX[n]) for n in I}
    w_ = weights(sv, faces_) ** 3
    high = sum(bil(HL[n], pview(n, sv)[0]) * w_[:, k] for k, n in enumerate(I)) / w_.sum(1)
    up_ = out_ + relief.moves(high, ds_, np.maximum(room_ + 2 * np.minimum(out_, 0), 0), depth_) * sm((kf - 0.6) / 0.3)
    smooth_body = sv, sN
    moved_ = sv + sN * up_[:, None]
    sv = relief.untorn(sv, moved_, np.concatenate([sq[:, [k, (k + 1) % 4]] for k in range(4)]), lambda x: (AD @ x) / (dg if x.ndim == 2 else dg.ravel()))
    rep["hair_kept_from_tearing"] = int((np.linalg.norm(sv - moved_, axis=1) > 0.0005).sum())
    rep["locks_mm"] = np.round(np.percentile(up_[kf > 0.9], [5, 50, 95]) * 1000, 1).tolist() if (kf > 0.9).any() else []
    t_ = np.cross(sv[sq[:, 2]] - sv[sq[:, 0]], sv[sq[:, 3]] - sv[sq[:, 1]])
    gN = unit(np.stack([np.bincount(sq.ravel(), weights=np.repeat(t_[:, k], 4), minlength=len(sv)) for k in range(3)], 1))
    gN *= np.sign((gN * sN).sum(1).mean())
    m_ = sm(np.abs(up_) / 0.0005)[:, None]
    sN = unit(sN * (1 - m_) + gN * m_)
    # --- strands
    ar = np.linalg.norm(np.cross(sv[sq[:, 2]] - sv[sq[:, 0]], sv[sq[:, 3]] - sv[sq[:, 1]]), axis=1) / 2 * 1e6
    ar = ar * (kf[sq].mean(1) > 0.45) * (0.35 + 0.65 * sm(ds[sq].mean(1) / 0.008)) * hairline.rooted(op_)
    ns_ = int(np.clip(ar.sum() * density, 2000, 60000))
    qi = rng.choice(nq, ns_, p=ar / ar.sum())
    ab = rng.random((ns_, 2))
    bb = np.stack(((1 - ab[:, 0]) * (1 - ab[:, 1]), ab[:, 0] * (1 - ab[:, 1]), ab[:, 0] * ab[:, 1], (1 - ab[:, 0]) * ab[:, 1]), 1)
    Rt = (sv[sq[qi]] * bb[..., None]).sum(1)
    Rn_ = unit((sN[sq[qi]] * bb[..., None]).sum(1))
    ruv = (qu[qi] * bb[..., None]).sum(1)
    kr = (kf[sq[qi]] * bb).sum(1)
    dr_ = (ds[sq[qi]] * bb).sum(1)
    fe = sm(dr_ / 0.010)
    w = weights(Rt, Rn_)
    bv = w.argmax(1)
    T = np.zeros((ns_, 3))
    co = np.zeros(ns_)
    for k, n in enumerate(I):
        s = bv == k
        xy, _ = pview(n, Rt[s])
        th = near(TH[n], xy)
        co[s] = near(CO[n], xy)
        T[s] = np.cos(th)[:, None] * AX[n][:, 0] - np.sin(th)[:, None] * AX[n][:, 1]
    T = unit(T - (T * Rn_).sum(1, keepdims=True) * Rn_)
    crown = gv[sk][gv[sk][:, 1].argmax()] + [0, 0, -0.02]
    gdir = Rt - crown
    gdir = unit(gdir - (gdir * Rn_).sum(1, keepdims=True) * Rn_)
    T *= np.sign((T * gdir).sum(1, keepdims=True) + 1e-9)
    thick = float(np.median(cKDTree(gv[sk]).query(sv[kf > 0.8], workers=8)[0]) * 1000)
    rep["hair_thickness_mm"] = round(thick, 1)
    c1 = 1 - curl
    Ls = (
        (np.clip(0.55 * thick, 3, 26) * c1 + (fuzz * 2.2 + 3) * curl)
        * (0.6 + 0.8 * rng.random(ns_))
        / 1000
        * sm((kr - 0.35) / 0.4) ** 0.5
        * (0.3 + 0.7 * fe)
    )
    # single curls stand out from the others as far as the outline of the photographed hair goes in and out
    loose_ = (rng.random(ns_) < relief.LOOSE * curl) & (kr > 0.8) & (dr_ > 0.01)
    Ls = np.where(loose_, np.maximum(Ls, depth_ * (2 + 2 * rng.random(ns_))), Ls)
    lift = np.clip(np.arcsin(np.clip(1.3 * fuzz / np.maximum(Ls * 1000, 1e-3), 0, 0.95)) / (np.pi / 2), 0.05, 0.9)
    lift = lift * (0.5 + rng.random(ns_))
    nc = max(ns_ // 22, 1)
    ci = rng.choice(ns_, nc, replace=False)
    j = cKDTree(Rt[ci]).query(Rt, workers=8)[1]
    cs = ci[j]
    A = unit(Rn_ * lift[:, None] + T * (1 - lift[:, None]) * (co[:, None] * 0.8 + 0.2) + 0.35 * curl * rng.normal(size=(ns_, 3)))
    M = 9
    t = np.linspace(0, 1, M)
    u1 = unit(np.cross(A, Rn_ + 1e-3))
    u2 = np.cross(A, u1)
    rad = curl * np.clip(0.5 * fuzz, 0.5, 2.2) / 1000 * (0.6 + 0.8 * rng.random(ns_))
    rad = np.where(loose_, depth_ * (0.2 + 0.2 * rng.random(ns_)), rad)
    turn = 2 * np.pi * (1.0 + 1.6 * curl) * (0.7 + 0.6 * rng.random(ns_))
    turn = np.where(loose_, 0.6 * turn, turn)
    pha = rng.random(ns_) * 2 * np.pi
    bend = -Rn_ * (1 - curl) * 0.35
    # walk along the photographed direction, staying on the hair body
    ks = cKDTree(sv)
    wp = [Rt]
    wn = [Rn_]
    cur, cd_, cn_ = Rt, T, Rn_
    for q in range(M - 1):
        cur = cur + cd_ * (Ls / (M - 1))[:, None]
        _, j = ks.query(cur, workers=8)
        cn_ = unit(cn_ + sN[j])
        cur = cur - (((cur - sv[j]) * sN[j]).sum(1)[:, None]) * sN[j]
        nd = cd_.copy()
        for k, n in enumerate(I):
            s = bv == k
            xy = pview(n, cur[s])[0]
            th = near(TH[n], xy)
            e = np.cos(th)[:, None] * AX[n][:, 0] - np.sin(th)[:, None] * AX[n][:, 1]
            ok_ = near(HM[n] * 1.0, xy)[:, None] * near(CO[n], xy)[:, None]
            e = e - (e * cn_[s]).sum(1, keepdims=True) * cn_[s]
            e = unit(e) * np.sign((e * cd_[s]).sum(1, keepdims=True) + 1e-9)
            nd[s] = cd_[s] * (1 - 0.75 * ok_) + e * 0.75 * ok_
        cd_ = unit(nd - (nd * cn_).sum(1, keepdims=True) * cn_)
        wp.append(cur)
        wn.append(cn_)
    wp, wn = np.stack(wp, 1), np.stack(wn, 1)
    fly = np.where(rng.random(ns_) < 0.12, 1.0, 0.18) * fuzz / 1000 * rng.random(ns_)
    SW = wp - Rn_[:, None] * 0.0003 + wn * (fly[:, None] * t**1.5 + 0.0004 * np.sin(np.pi * t) + 0.0002)[..., None]
    PT = (
        Rt[:, None]
        - Rn_[:, None] * 0.0004
        + A[:, None] * (Ls[:, None] * t)[..., None]
        + bend[:, None] * (Ls[:, None] * t**2)[..., None] * lift[:, None, None]
    )
    ang = pha[:, None] + turn[:, None] * t
    hel = (rad[:, None] * np.minimum(t * 3, 1))[..., None] * (np.cos(ang)[..., None] * u1[:, None] + np.sin(ang)[..., None] * u2[:, None])
    PT = PT + hel
    PT = PT * (1 - (0.55 * t**1.2)[None, :, None]) + (PT[cs] + (Rt - Rt[cs])[:, None] * 0.35) * (0.55 * t**1.2)[None, :, None]
    hgt = ((PT - Rt[:, None]) * Rn_[:, None]).sum(-1).max(1)
    rs = float(np.clip(fuzz * 1.1 / 1000 / max(np.percentile(hgt[~loose_], 80), 1e-6), 0.2, 1.6))
    high_ = np.where(loose_, np.minimum(depth_ * (0.4 + 0.8 * rng.random(ns_)) / np.maximum(hgt, 1e-6), 1.6), rs * (0.25 + 0.75 * fe))
    rep["loose_curls"] = int(loose_.sum())
    PT = PT + ((high_[:, None] - 1) * np.maximum(((PT - Rt[:, None]) * Rn_[:, None]).sum(-1), 0))[..., None] * Rn_[:, None]
    rep["strand_height_scale"] = round(rs, 2)
    mx = curl**0.7
    PT = PT * mx + SW * (1 - mx)
    tan = unit(np.gradient(PT, axis=1))
    sd_ = unit(np.cross(tan, Rn_[:, None]))
    sd2 = np.cross(tan, sd_)
    ra = ((rng.random(ns_) - 0.5) * np.radians(110))[:, None, None]
    sd_ = sd_ * np.cos(ra) + sd2 * np.sin(ra)
    wd = (0.00016 * (1 - 0.75 * t**2))[None, :, None]
    PT = under_ear(PT.reshape(-1, 3), 1.0)[0].reshape(PT.shape)
    rn = unit(np.cross(sd_, tan))
    rn *= np.sign((rn * Rn_[:, None]).sum(-1, keepdims=True) + 1e-9)
    away_ = hairline.astray(PT, sv, 0.010 + 2 * depth_ * loose_)
    rep["strands_in_the_air_removed"] = int(away_.sum())
    on_ = ~hairline.turns_back(wp) & ~away_
    PT, sd_, rn, Rn_, ruv, qi, bb, ns_ = PT[on_], sd_[on_], rn[on_], Rn_[on_], ruv[on_], qi[on_], bb[on_], int(on_.sum())
    rep["strands_that_turned_back_removed"] = int((~on_ & ~away_).sum())
    SV = []
    SNn = []
    SF = []
    b0 = np.arange(ns_)[:, None] * M * 2 + np.arange(M - 1) * 2
    for g_s in (1, -1):
        q = np.stack((PT - sd_ * wd, PT + sd_ * wd), 2) + rn[:, :, None] * g_s * 0.00001
        f = np.stack((b0, b0 + 1, b0 + 3, b0, b0 + 3, b0 + 2), -1).reshape(ns_, -1, 3)
        q = q.reshape(-1, 3)
        fn = np.cross(q[f[:, 5, 1]] - q[f[:, 5, 0]], q[f[:, 5, 2]] - q[f[:, 5, 0]])
        fl = (fn * rn[:, M // 2]).sum(1) * g_s < 0
        f[fl] = f[fl][:, :, ::-1]
        SV.append(q)
        SF.append(f.reshape(-1, 3) + len(q) * (g_s < 0))
        SNn.append(np.repeat(unit(0.45 * g_s * rn + Rn_[:, None] * 0.75), 2, 1).reshape(-1, 3))
    SV, SNn, SF = np.concatenate(SV), np.concatenate(SNn), np.concatenate(SF)
    SU = np.tile(np.repeat(ruv[:, None], M * 2, 1).reshape(-1, 2), (2, 1))
    (locks_v, locks_n), (sv, sN) = (sv, sN), smooth_body
    say("strands", ns_, "triangles", len(SF), "length mm", np.percentile(Ls * 1000, [10, 50, 90]).round(1), "lift", np.median(lift).round(2))

    def repaint(on, amount, colour_, photo=None, only=None):
        """mix colour_ into the texture of the triangles whose corners are all in on, by the amount at each corner; with photo, colour_ holds what photo(P, colour_, old colours) needs to give the colours of the texels and how far to trust them; only: masks of the triangles of the region, where not all of them are meant"""
        meant = np.zeros(len(all_f), bool)
        am_, cv_, ev_ = np.zeros(len(all_v)), np.zeros((len(all_v), colour_.shape[1])), np.zeros(len(all_v), bool)
        for k, ((_, v, f), r) in enumerate(zip(MS, reg)):
            i_ = first_[k] + np.flatnonzero(r)
            am_[i_], cv_[i_], ev_[i_] = [x[off[k] : off[k + 1]] for x in (amount, colour_, on)]
            if only is not None:
                meant[first_face[k] + np.flatnonzero(in_u[k])[only[k]]] = True
        here = ev_[all_f].all(1) & (am_[all_f].max(1) > 0.02)
        points = np.concatenate([v for _, v, _ in MS])
        for y, x, fd, wb in sheet.places(here if only is None else here & meant):
            g_f = all_f[fd]
            al = (am_[g_f] * wb).sum(1)[:, None]
            c_ = (cv_[g_f] * wb[..., None]).sum(1)
            if photo is not None:
                c_, s_ = photo((points[g_f] * wb[..., None]).sum(1), c_, TX[y, x])
                al = al * s_[:, None]
            TX[y, x] = TX[y, x] * (1 - al) + c_ * al

    # --- hair colour that the generator painted on the ear itself is replaced by the colour of the ear
    if ZE and EAR.any():
        ei = np.flatnonzero(EAR)
        nb = cKDTree(U[ei]).query(U[ei], k=16, workers=8)[1]
        if len(vote) == len(ei):
            bad = sm((vote - 0.3) / 0.35)
            ok_ = vote < 0.15
            rep["ear_vertices_repainted"] = int((bad > 0.5).sum())
            if ok_.sum() > 100 and (bad > 0.5).sum() > 20:
                dk, jk = cKDTree(U[ei][ok_]).query(U[ei], k=24, workers=8)
                wk = 1 / (dk + 0.002) ** 2
                nc_ = (cU[ei][ok_][jk] * wk[..., None]).sum(1) / wk.sum(1)[:, None]
                nc_ = nc_[nb].mean(1)
                BU = np.zeros(len(U))
                BU[ei] = bad
                CU = np.zeros((len(U), 3))
                CU[ei] = nc_
                repaint(EAR, BU, CU)
                painted = True
            say("ear repainted", rep["ear_vertices_repainted"])
    # --- write: old hair triangles out, hair body and strands in
    w_ = Writer(d, b)
    if calmed is not None:
        rep["skin_calmed_vertices"] = calm(d, b, w_, moving[0], calmed)
    ts_ = cKDTree(sv)
    DU = TN.query(U, workers=8)[0]
    dd_, jj = ts_.query(U, workers=8)
    full = kf > 0.7
    df_ = cKDTree(sv[full]).query(U, workers=8)[0]
    up = ((U - sv[jj]) * sN[jj]).sum(1)
    HU = HU | ((kf[jj] > 0.9) & (dd_ < 0.02) & ~EAR & (ow == 0) & ~garment)
    # the skin of the neck between hair, face and garment comes from the portraits
    face_ = (cKDTree(gv[z["hockey_mask"]]).query(U, workers=8)[0] < 0.004) & (U[:, 1] < gv[z["eyes"]][:, 1].mean())
    region = ~EAR & ~face_ & ~garment & (HU & (U[:, 1] > chin_y - 0.14) | (off_skin < 0.03) & (U[:, 1] > chin_y - 0.10) & (U[:, 1] < gv[z["ears"]][:, 1].max()))
    below = (U[:, 1] < chin_y - 0.03) | (U[:, 1] < chin_y + 0.05) & (off_skin > 0.03)  # raised arms bring the shoulders to the height of the chin
    if length is not None:
        sure_ = HU & (pr > 0.8)
        near_to = lambda m: distance(LU[np.random.default_rng(0).choice(np.flatnonzero(m), min(int(m.sum()), 4000), replace=False)], LU)
        dark_ = near_to(sure_) < near_to(face_) if min(sure_.sum(), face_.sum()) > 12 else False
        region = on_the_neck(region, HU, below, off_skin, np.abs(U[:, 0] - np.median(gv[sk][:, 0])), dark_, rep["garment_in_the_colour_of_the_hair"])
    # direction of the surface over a few millimetres, from the neighbours that face the same way: the inner wall lies just behind it
    j_ = cKDTree(U).query(U, k=32, workers=8)[1]
    SM = unit((UN[j_] * ((UN[j_] * UN[:, None]).sum(-1) > 0.3)[..., None]).sum(1))
    # the last millimetres around the hairline carry the photograph: there it is darker than the generated skin, so its continuation from the face stops short of the hair
    near_hair = {n: hairline.photo_share(edt(~HMF[n]) / PX[n]) for n in I}

    def rim_photo(P, A, _old):
        w = weights(P, unit(A[:, :3])) ** 3
        w /= w.sum(1, keepdims=True)
        s_ = sum(bil(near_hair[n], pview(n, P)[0]) * w[:, k] for k, n in enumerate(I))
        c_ = colour(P, unit(A[:, :3]), 1 - A[:, 3:4])
        lump_share = (sm(A[:, 4]) * (1 - s_.clip(0, 1)))[:, None]
        if lump_share.any():  # as it is in the pictures: the colours above go on with hair where the portraits show none
            bare_ = sum(np.clip(bil(I[n], pview(n, P)[0]), 0, 1) * w[:, k : k + 1] for k, n in enumerate(I))
            c_ = c_ * (1 - lump_share) + np.clip(bare_ * skin_tone, 0, 1) * lump_share
        c_ = np.where(A[:, 3:4] > 0.5, c_, hairline.face_goes_on(P, c_, face_front, face_colour))
        return c_, np.maximum(s_.clip(0, 1), np.maximum(sm(A[:, 3]), sm(A[:, 4] / 0.5)))

    # the pressed lumps get skin from the portraits, in the tone of the finished forehead
    skin_tone, lump_ = np.ones(3), np.zeros(len(U))
    if lump.any():
        lump_ = np.maximum(lump, sm((fld(lump * 1.0, 3.0) - 0.15) / 0.35)) * ~EAR * ~garment
        k_ = []
        if len(face_front) and "front" in I:  # bare forehead near them, clear of the hair in the picture
            k_ = np.flatnonzero((face_front[:, 1] > eyes_y + 0.02) & (cKDTree(U[lump]).query(face_front, workers=8)[0] < 0.05) & (near(edt(~HM["front"]) / PX["front"], pview("front", face_front)[0]) > 6))
        if len(k_) > 50:
            shown = np.clip(bil(I["front"], pview("front", face_front[k_])[0]), 0, 1)
            skin_tone = np.exp(np.clip(np.median(np.log(face_colour[k_] + 0.02) - np.log(shown + 0.02), 0), -0.3, 0.3))
        rep["skin_tone_of_the_pressed_lumps"] = np.round(skin_tone, 3).tolist()

    rim_ = HU | ((cKDTree(U[HU]).query(U, workers=8)[0] < 0.008) & ~EAR & ~garment) | (lump_ > 0)
    bare_neck = region & ~HU if length is not None else np.zeros(len(U), bool)
    rim_ &= ~only_hangs(bare_neck, U[:, 1], gv[z["ears"]][:, 1].min())
    stands_ = np.maximum(low, HU * (1 - hairline.skin_shines_through(off_skin)))  # a lock before the cheek does not take the colour of the cheek
    if length is not None:
        stands_ = np.maximum(stands_, HU * falls(U[:, 1] - eyes_y))
    to_lump = cKDTree(U[lump]).query(U, workers=8)[0] if lump.any() else np.full(len(U), 1.0)
    stands_ = stands_ * sm((to_lump - 0.001) / 0.006)  # hair next to a pressed lump turns into skin over a few millimetres
    repaint(rim_, rim_ * 1.0, np.c_[SM, stands_, lump_ * (1 - stands_)], rim_photo)
    painted = True
    skin_in = lambda n: near(I[n], pview(n, U[face_ & SEEN[n]])[0])
    # through the opening that was cut for the new face the side pictures would see the inner wall of the head
    face_first = np.cumsum([0] + [d["accessors"][q["attributes"]["POSITION"]]["count"] for q in face_parts])
    new_face = np.concatenate([np.zeros((0, 3), int)] + [accessor(d, b, q["indices"]).reshape(-1, 3).astype(int) + a for q, a in zip(face_parts, face_first)])
    open_view = lambda n: SEEN[n] & ~out_of_sight(*pview(n, U), *pview(n, photo_face), new_face, 0.004 / S0)
    views = [
        (n, lambda X, n=n: pview(n, X)[0], SM @ AX[n][:, 2], open_view(n), I[n], HM[n] if length is None else HM[n] | loose_strands(I[n], HM[n], PX[n], skin_in(n)), BG[n] | (edt(~EM[n]) < 2 * PX[n]) if EM[n].any() else BG[n], PX[n])
        for n in ("right", "left", "back")
    ]
    amount, share, photo, tone, rep["neck"] = neck_paint(U, cU, region, HU, face_, shoulders, HU & (pr > 0.8), photo_face, views, rng, length is not None)
    say("neck repainted", rep["neck"])
    if amount is not None and lump.any():  # hair around a pressed lump has its colours already, and the paint of the neck would end there in a step
        fade = np.where(U[:, 1] > eyes_y, sm((to_lump - 0.006) / 0.008), 1.0)
        amount, tone = amount * fade, tone * fade[:, None]
    if amount is not None and length is not None:
        fade = up_to_the_eyes(U[:, 1], eyes_y)
        amount, tone = amount * fade, tone * fade[:, None]
    if amount is not None:
        retone = lambda P, w, old: ((old + 0.02) * np.exp(w) - 0.02, np.ones(len(P)))
        repaint(region & ~bare_neck, np.abs(tone).max(1) > 1e-3, tone, retone)
        repaint(region & ~bare_neck, amount, share, photo)
        painted = True
        if length is not None:
            now_ = TX[np.clip((uU[:, 1] * th_).astype(int), 0, th_ - 1), np.clip((uU[:, 0] * tw_).astype(int), 0, tw_ - 1)]  # with what was painted since
            c_, a_ = photo(U, share)
            a_ = a_ * amount * region
            c_ = np.where(a_[:, None] > 0.5, c_, np.clip((cU + 0.02) * np.exp(tone) - 0.02, 0, 1))
            some = lambda m: rng.choice(np.flatnonzero(m), min(int(m.sum()), 4000), replace=False)
            face_skin, sure_ = LU[some(face_)], HU & (pr > 0.8)
            sure_ = LU[some(sure_)] if sure_.sum() > 12 else None

            def like_skin(x):
                if sure_ is None:
                    return np.ones(len(x))
                a_skin, a_hair = distance(face_skin, x), distance(sure_, x)
                return sm((a_hair / np.maximum(a_hair + a_skin, 1e-6) - 0.45) / 0.2)

            clean_ = bare_neck * like_skin(code(now_))
            change = whole_neck(now_, c_, clean_ * like_skin(code(c_)), lambda x: fld(x * bare_neck, 15.0)) * bare_neck[:, None]
            cloth_like = distance(LU[some(shoulders)], LU) < distance(face_skin, LU)
            change[bare_neck] *= goes_on(U[bare_neck], U[below & ~region & ~HU & ~EAR & ~face_ & ~garment & ~cloth_like])[:, None]
            repaint(bare_neck, bare_neck * 1.0, change, retone)
            c_ = np.clip((now_ + 0.02) * np.exp(change) - 0.02, 0, 1)
            a_, c_ = even_skin(U, c_, bare_neck, clean_, cU[some(face_)], cU[some(shoulders)], cloth=U[below & ~region & ~HU & ~EAR & ~face_ & cloth_like])
            rep["neck"]["evened"] = int((a_ > 0.5).sum())
            repaint(bare_neck, a_, c_, lambda P, w, old: (w, spots(old, w)))
    # hair that hangs before the shoulder on one picture of the sheet and behind it on another is only painted on the garment
    if length is None and crops.get("figures"):
        all_n = np.concatenate([accessor(d, b, q["attributes"]["NORMAL"]).astype("f8") for q, _, _ in MS])
        uv_ = np.concatenate(uvs)
        all_c = TX[np.clip((uv_[:, 1] * th_).astype(int), 0, th_ - 1), np.clip((uv_[:, 0] * tw_).astype(int), 0, tw_ - 1)].astype("f8")
        own = np.concatenate([np.full(len(v), k == 0) for k, (_, v, _) in enumerate(MS)])
        some = lambda x: x[rng.choice(len(x), min(len(x), 3000), replace=False)]
        # the generated hair can have another hue than the photographed one
        hair_ = np.concatenate([some(cU[HU & (U[:, 1] > chin_y)])] + [some(I[n][m]) for n in I if (m := deep_inside(HM[n], PX[n])).any()])
        amount_, fill_, share_, tone_, rep["hair_painted_on_the_garment"] = stains.on_the_garment(
            all_v, all_n, all_c, own & (all_v[:, 1] < chin_y - 0.02) & (all_v[:, 1] > chin_y - 0.5), U[HU & (U[:, 1] > chin_y - 0.03)], hair_, some(cU[face_]),
            {n: (crops["figures"][n], crops[n], I[n], HM[n], PX[n] * 1000, lambda X, n=n: pview(n, X)[0], all_n @ AX[n][:, 2]) for n in I}, chin_y, np.median(gv[sk][:, 0]), all_v @ AX["front"][:, 2], floor_)
        here = np.maximum(amount_, share_)[all_f].max(1) > 0.02
        for y, x, fd, wb in sheet.places(here):
            al, sh_ = ((k_[all_f[fd]] * wb).sum(1)[:, None] for k_ in (amount_, share_))
            c_ = np.clip((TX[y, x] + 0.02) * np.exp(sh_ * tone_) - 0.02, 0, 1)
            TX[y, x] = c_ * (1 - al) + (fill_[all_f[fd]] * wb[..., None]).sum(1) * al
        painted |= bool(here.any())
        say("hair painted on the garment", rep["hair_painted_on_the_garment"])
    old_ends = np.zeros(len(U), bool)
    if length is not None:
        cloth_ = ~EAR & ~face_ & (ow == 0) & below & ~region

        # a picture counts where it sees the garment itself and not a sleeve or its outline before it
        W_, to_white = np.zeros((len(U), len(I))), {n: edt(~BG[n]) / PX[n] for n in I}
        for k, n in enumerate(I):
            clear = near(to_white[n], pview(n, U)[0]) > 2
            W_[:, k] = SEEN[n] * clear * sm((SM @ AX[n][:, 2] - 0.15) / 0.5) ** 2
        flat_photo = {n: cv2.GaussianBlur(I[n], (0, 0), 0.5 * PX[n]) for n in I}
        some = lambda x: x[rng.choice(len(x), min(len(x), 3000), replace=False)]
        k_ = np.flatnonzero(cloth_ & ~HU & (stain_ < 0.05) & (W_[:, 0] > 0.3))
        front_ = list(I)[0]
        fabric_ = near(flat_photo[front_], pview(front_, U[k_])[0])
        hair_ = np.concatenate([some(flat_photo[n][deep_inside(HM[n], PX[n])]) for n in I])
        skin_ = near(flat_photo[front_], pview(front_, face_front[face_out @ AX[front_][:, 2] > 0.6])[0])
        white = np.concatenate([some(flat_photo[n][BG[n]]) for n in I if BG[n].any()])
        rep["hair_ends"] = {"samples": [len(fabric_), len(hair_), len(skin_), len(white)]}
        if min(rep["hair_ends"]["samples"]) > 200:
            judge = shows(some(hair_), some(fabric_), np.r_[some(skin_), some(white)])
            step_ = np.zeros(3)
            qb = np.flatnonzero(sv[sq][:, :, 1].max(1) < chin_y)
            if len(qb):
                y, x = (i_.ravel() for i_ in np.mgrid[:K, :K])
                y, x = (qb // side * K)[:, None] + y, (qb % side * K)[:, None] + x
                AT[y, x] = without_cloth(AT[y, x], hair_, fabric_)

            def from_pictures(P, w, cloth, hair):
                """colour in the pictures and how well they show it; cloth, hair: how much of either belongs here"""
                c_, all_ = np.zeros((len(P), 3)), np.zeros(len(P))
                for k, n in enumerate(I):
                    xy = pview(n, P)[0]
                    trust, fabric = judge(np.clip(bil(flat_photo[n], xy), 0, 1))
                    t_ = w[:, k] * trust * (cloth * fabric + hair * (1 - fabric) * solid(near(to_white[n], xy)))
                    c_ += (np.clip(bil(I[n], xy), 0, 1) + step_ * fabric[:, None]) * t_[:, None]
                    all_ += t_
                return np.clip(c_ / np.maximum(all_, 1e-6)[:, None], 0, 1), all_

            here = cloth_ & ~HU
            lit = np.flatnonzero(HU & (U[:, 1] < chin_y))
            hair_c, w_c = from_pictures(U[lit], W_[lit], 0, 1)
            pure = (w_c > 0.3) & (judge(hair_c)[1] < 0.1)  # not where the garment shines through the ends
            lit, hair_c = lit[pure], hair_c[pure]
            stain_ = np.where(here, np.maximum(stain_, gaps(some(fabric_), some(white), cU)), stain_)
            clean_ = here & (stain_ < 0.05) & (cKDTree(U[HU]).query(U, workers=8)[0] > 0.01)
            near_, fill_, off_, mean_ = np.zeros(len(U)), cU.copy(), np.zeros(len(U)), cU.copy()
            old_ends = stays(U, HU, below, region, cloth_, None if amount is None else amount * photo(U, share)[1], off_skin) & (min(len(lit), clean_.sum()) > 200)  # the generated hair, where the new one ends before it
            if min(len(lit), clean_.sum()) > 200:
                k_ = here | old_ends
                off_ = stands_off(U, off_skin, old_ends, clean_ & (W_.sum(1) > 0.3))
                mean_[old_ends] = mean_colour(U[old_ends], cU[old_ends])
                near_[k_], fill_[k_] = unseen(U[k_], U[lit], hair_c, clean_[k_], cU[k_], BW[k_][:, ARMS].sum(1), HU[k_] * 1.0)
            c_, seen_w = np.zeros((len(U), 3)), np.zeros(len(U))
            c_[here], seen_w[here] = from_pictures(U[here], W_[here], 1, near_[here])
            amount_, step_ = ends(U, HU, cloth_, stain_, cU, c_, seen_w)
            amount_, stain_ = np.where(old_ends, 1, amount_), np.where(old_ends, 1, stain_)

            def ends_photo(P, w, old):
                views, near, stained, off, fill, mean = np.split(w, np.cumsum([len(I), 1, 1, 1, 3]), 1)
                c_, all_ = from_pictures(P, views, 1 - off[:, 0], near[:, 0])
                t_ = sm(all_ / 0.3)
                fill = strands(fill, old, mean, off[:, 0])
                return c_ * t_[:, None] + fill * (1 - t_)[:, None], np.maximum(t_, stained[:, 0])

            repaint(here | old_ends, amount_, np.c_[W_, near_, stain_, off_, fill_, mean_], ends_photo)
            painted = True
            rep["hair_ends"].update(repainted=int((amount_ > 0.5).sum()), step=np.round(step_, 2).tolist())
    # the ears and the skin next to them, which the other steps leave alone, take the side pictures
    to_hair = {n: (edt(~HM[n]) / PX[n]).astype("f4") for n in ZE}
    soft = {n: cv2.GaussianBlur(I[n], (0, 0), PX[n]) for n in ZE}
    in_ear_ = {n: np.clip(1.5 - edt(~EM[n]) / PX[n] / 2, 0, 1).astype("f4") for n in ZE}  # 1 on the photographed ear and 1 mm around it, 0 from 3 mm
    at_face = cKDTree(face_front)
    # the generated ear carries spots of hair on its back; the hair body does not cover them
    ear_hair = np.zeros(len(U), bool)
    if EAR.any():
        ear_hair[HU] = cKDTree(U[EAR]).query(U[HU], workers=8)[0] < 0.0025
    settles = {}
    for n in ZE:
        look = ear_paint.stretch(*EL[n])
        # finished skin around this ear: the new face and the painted neck
        rings = [(face_front, face_out, face_colour)]
        if amount is not None:
            k_ = region & ~HU & (amount > 0.5)
            rings.append((U[k_], SM[k_], TX[np.clip((uU[k_, 1] * th_).astype(int), 0, th_ - 1), np.clip((uU[k_, 0] * tw_).astype(int), 0, tw_ - 1)]))
        around = []
        for P, N_, c_ in rings:
            xy, zz = pview(n, P)
            o_ = bil(OE[n].astype("f4"), xy)
            k_ = (o_ > 3) & (o_ < ear_paint.FAR + 12) & (N_ @ AX[n][:, 2] > 0.4) & (zz > near(ZB[n], xy) - 0.003 / S0) & (bil(to_hair[n], xy) > 2)
            around.append(np.c_[P[k_], np.clip(bil(soft[n], xy[k_]), 0, 1), c_[k_]])
        around = np.concatenate(around)
        xy, zz = pview(n, face_front)
        k_ = (bil(OE[n].astype("f4"), xy) > ear_paint.FAR) & (face_out @ AX[n][:, 2] > 0.4) & (zz > near(ZB[n], xy) - 0.003 / S0) & (bil(to_hair[n], xy) > 2)
        cheek = np.clip(bil(soft[n], xy[k_]), 0, 1), face_colour[k_]
        settle = settles[n] = ear_paint.settle(around[:, :3], around[:, 3:6], around[:, 6:], cheek)
        rep["ear_skin_tone_" + n] = np.round(np.median(settle(U[EAR & (pview(n, U)[1] > np.median(pview(n, gv[sk])[1]))]), 0), 3).tolist() if EAR.any() else []

        def ear_photo(P, A, old, n=n, look=look, settle=settle, around_=(around[:, :3], around[:, 6:])):
            xy, zz = pview(n, P)
            o_ = bil(OE[n].astype("f4"), xy)
            s_ = ear_paint.share(o_, unit(A[:, :3]) @ AX[n][:, 2], zz > near(ZB[n], xy) - 0.003 / S0)[:, None]
            there = look(xy, o_)
            c_ = ear_paint.without_glare(P, np.clip(bil(I[n], there) * settle(P, o_), 0, 1), o_, *around_, np.clip(bil(in_ear_[n], there), 0, 1))
            e_ = A[:, 3:4]
            s_ = s_ * np.where(e_ > 0.5, ear_paint.clear_of_hair(bil(to_hair[n], there))[:, None], 1)
            e_ = e_ * ear_paint.known(o_, A[:, 4])[:, None]
            t_ = s_ + (1 - s_) * e_
            join = ear_paint.join(at_face.query(P, workers=8)[0] * 1e3, o_)
            rest = np.clip(old * tone_, 0, 1) if seen_ is None else ear_paint.unseen(P, old, o_, seen_, around_)
            return (c_ * s_ + rest * (1 - s_) * e_) / np.maximum(t_, 1e-6), t_[:, 0] * join

        xy, zz = pview(n, U)
        here = (zz > np.median(pview(n, gv[sk])[1])) & (bil(OE[n].astype("f4"), xy) < ear_paint.FAR) & ~garment
        tone_, seen_ = np.ones(3), None
        k_ = here & EAR
        c_, s_ = ear_photo(U[k_], np.c_[SM[k_], np.zeros((k_.sum(), 2))], cU[k_])
        tone_ = ear_paint.gain(c_, cU[k_], s_)
        rep["ear_tone_" + n] = np.round(tone_, 3).tolist()
        if (s_ > 0.9).sum() > 200:
            seen_ = U[k_][s_ > 0.9], c_[s_ > 0.9], cU[k_][s_ > 0.9]
        repaint(here, here * 1.0, np.c_[SM, EAR | (here & (~HU | ear_hair) & ~low), EAR], ear_photo)
        painted = True
    if ZE:
        t_, P_, was_, much_ = in_openings
        new_ = was_.reshape(-1, 3).copy()
        for n in ZE:
            xy, zz = pview(n, P_)
            side_ = zz > np.median(pview(n, gv[sk])[1])
            o_ = bil(OE[n].astype("f4"), xy[side_])
            there = ear_paint.stretch(*EL[n])(xy[side_], o_)
            new_[side_] = ear_paint.behind(np.clip(bil(soft[n], there), 0, 1), o_, bil(to_hair[n], there), np.clip(et, 0, 1), settles[n](P_[side_], o_))
        new_ = np.clip(was_ * (1 - much_) + new_.reshape(-1, K, K, 3) * much_, 0, 1)
        for i_, (y, x) in enumerate(zip(*np.divmod(t_, side))):
            AT[y * K : (y + 1) * K, x * K : (x + 1) * K] = new_[i_]
    first, same = np.unique((U * 1e5).round().astype("i8"), axis=0, return_index=True, return_inverse=True)[1:]
    same = first[same.ravel()]  # a point that lies on a seam of the texture is there more than once
    tri_u, in_u = [], []  # the triangles of the region, and which ones of each part they are
    for k, ((_, v, f), r) in enumerate(zip(MS, reg)):
        at = np.full(len(v), -1)
        at[r] = off[k] + np.arange(off[k + 1] - off[k])
        in_u.append((at[f] >= 0).all(1))
        tri_u.append(at[f][in_u[-1]])
    # the paint of the garment runs over the edge of its collar onto the neck, and the other way round
    if amount is not None:
        c_ = TX[np.clip((uU[:, 1] * th_).astype(int), 0, th_ - 1), np.clip((uU[:, 0] * tw_).astype(int), 0, tw_ - 1)]
        neck_ = region & ~HU & (amount > 0.5) & (U[:, 1] < chin_y)
        cloth_of = collar.tell_apart(c_[shoulders], c_[neck_]) if min(shoulders.sum(), neck_.sum()) > 500 else None
        if cloth_of is not None:
            at = ~HU & ~low & ~EAR & ~face_ & (U[:, 1] < chin_y + 0.05)  # in the nape a collar reaches the height of the chin
            t_ = np.concatenate(tri_u)
            here = at[t_].all(1)
            uv_ = uU[t_[here]].mean(1)
            c_ = TX[np.clip((uv_[:, 1] * th_).astype(int), 0, th_ - 1), np.clip((uv_[:, 0] * tw_).astype(int), 0, tw_ - 1)]
            cloth = cloth_of(c_)
            new = collar.sides(U, same[t_[here]], cloth)
            band, value, paint = collar.clean(U, same[t_[here]], c_, cloth, new)
            if band.any():
                only = np.zeros(len(t_), bool)
                only[np.flatnonzero(here)[band]] = True
                only = np.split(only, np.cumsum([len(x) for x in tri_u])[:-1])
                repaint(at, at * 1.0, value[same], lambda P, w, _old: paint(P, w), only)
            rep["collar"] = [int((cloth & ~new).sum()), int((~cloth & new).sum())]
        else:
            rep["collar"] = "garment and skin look alike"
    # what is around the glints has new colours now
    uv_, more = flat_uv.move(np.concatenate(uvs), all_v, all_f, TX)
    uvs = np.split(uv_, first_[1:-1])
    rep["glints_removed"] = [glints, more]
    glints += more
    if painted:
        m0 = d["materials"][0]["pbrMetallicRoughness"]
        m0["baseColorTexture"] = dict(m0["baseColorTexture"], index=w_.png(Image.fromarray((TX * 255).round().clip(0, 255).astype("u1"))))
    gone = HU & (DU > 0.012) & (df_ < 1.3 * np.abs(up) + 0.005)
    # and what is left of the old surface right under it: another way to follow the bones would bring it through at the nape
    deep = buried(U, sv, np.where(border(sq, len(sv)), 0, kf if length is None else closed(kf, sq, sv[:, 1] < chin_y))) & ~EAR
    rep["buried_old_surface_removed"] = int((deep & ~gone).sum())
    gone |= crumb_u | deep
    keep = HU & ~gone
    mvo = -sN[jj] * (np.maximum(up + 0.0008, 0) * sm((kf0[jj] - 0.3) / 0.4) * HU * (dd_ < 0.03) * sm((DU - 0.0005) / 0.005))[:, None]
    mvo[HU] = under_ear(U[HU] + mvo[HU])[0] - U[HU]
    beside = hairline.press_beside(up, dd_, kf0[jj]) * (~HU & ~EAR & ~garment & (ow == 0))
    # small islands of the old surface between the hair
    over = np.where((dd_ < hairline.BESIDE) & ~EAR & ~garment, up + (mvo * sN[jj]).sum(1), np.inf)
    island = hairline.chips(U, same[np.concatenate(tri_u)], over)[same]
    beside = np.where(island, np.maximum(over + 0.8e-3, beside), beside)
    rep["old_islands_pressed_under_the_hair"] = int(island.sum())
    mvo -= sN[jj] * beside[:, None]
    rep["skin_pressed_under_the_hairline"] = int((beside > 0).sum())
    # lumps of old hair that are painted as skin now are levelled to the skin around them
    flat = np.zeros(len(U))
    if amount is not None:
        gu_ = unit(gn_[gs_[cKDTree(gv[gs_]).query(U, workers=8)[1]]])
        facing = (UN * gu_).sum(1)
        covered = (kf[jj] > 0.35) & (dd_ < 0.012)
        bare = HU & ~covered
        if bare.any():
            flat = fld(sm((0.010 - cKDTree(U[bare]).query(U, workers=8)[0]) / 0.006) * sm((amount - 0.3) / 0.4) * (ow == 0), 3.0) * ~covered
            use = (ow == 0) & ~garment & ~EAR & (facing > 0.2) & (amount > 0.3)
            level = np.where(use, off_skin, 0.0)
            for _ in range(2):  # the second round leaves out what stands above the mean
                mean = fld(level * use, 12.0) / np.maximum(fld(use * 1.0, 12.0), 1e-3)
                level = np.minimum(level, mean + 0.0005)
            flat *= (facing > -0.3) & (np.abs(off_skin - mean) < 0.012) & (fld(use * 1.0, 12.0) > 0.05)
            mvo += gu_ * ((mean - off_skin) * flat)[:, None]
        rep["bare_lumps_levelled"] = int((flat > 0.5).sum())
    HR = []
    NP = []
    for k, ((_, v, _), r) in enumerate(zip(MS, reg)):
        x = np.zeros(len(v), bool)
        x[r] = gone[off[k] : off[k + 1]]
        HR.append(x)
        y = v.copy()
        y[r] += mvo[off[k] : off[k + 1]]
        NP.append(y)
    rep.update(
        old_hair_removed=int(gone.sum()),
        old_hair_pressed_under=int((np.abs(mvo).max(1) > 0).sum()),
        pressed_mm_p95=round(float(np.percentile(np.linalg.norm(mvo[keep], axis=1), 95) * 1000), 1) if keep.any() else 0,
    )
    turned = []
    for k, ((q, _, _), r) in enumerate(zip(MS, reg)):
        t_ = flat[off[k] : off[k + 1], None]
        nn_ = accessor(d, b, q["attributes"]["NORMAL"]).astype("f8")
        if t_.max() > 0:
            nn_[r] = unit(nn_[r] * (1 - t_) + gu_[off[k] : off[k + 1]] * t_)
        turned.append(nn_)
    # old hair triangles that the move stretched into long shards go too (the hair body is behind them)
    ed_ = lambda y, f: np.linalg.norm(y[f] - y[np.roll(f, 1, 1)], axis=2).max(1)
    KF, hair_ = [], []
    nst = nsh = 0
    under = (kf[jj] > 0.7) & (dd_ < 0.010)
    for k, ((q, v, f), x, h_, y, r) in enumerate(zip(MS, HR, HV, NP, reg)):
        l1 = ed_(y, f)
        c_ = np.zeros(len(v), bool)
        c_[r] = under[off[k] : off[k + 1]]
        st_ = c_[f].all(1) & h_[f].any(1) & (l1 > 0.004) & (l1 > 2.5 * ed_(v, f))
        c_ = np.zeros(len(v), bool)
        c_[r] = crumb_u[off[k] : off[k + 1]]
        # what is left of the old hair before the new face only shows as shreds at the rim of the hair body
        t_ = h_[f].any(1)
        t_[t_] = hairline.before_face(y[f[t_]].mean(1), face_front, face_out)
        behind = np.zeros(len(v), bool)
        behind[r] = (dd_ < hairline.BESIDE)[off[k] : off[k + 1]]
        t_ |= hairline.ragged(f, t_, behind)
        nsh += int(t_.sum())
        k_ = ~x[f].all(1) & ~st_ & ~c_[f].any(1) & ~t_
        nst += int((st_ & ~x[f].all(1)).sum())
        KF.append(k_)
        hair_.append(h_[f].any(1))
    # the cut must not leave pieces of the old hair that hang on nothing
    start = np.cumsum([0] + [len(v) for _, v, _ in MS])
    all_, hair_ = np.concatenate([f + a for (_, _, f), a in zip(MS, start)]), np.concatenate(hair_)
    shred = hairline.loose(np.concatenate([v for _, v, _ in MS]), all_, np.concatenate(KF)) & hair_
    rep["loose_old_hair_removed"] = int(shred.sum())
    ends_f = []
    for (q, _, f), k_, t_ in zip(MS, KF, np.split(shred, np.cumsum([len(k_) for k_ in KF])[:-1])):
        k_ &= ~t_
        r = reg[len(ends_f)]
        x = np.zeros(len(r), bool)
        x[r] = old_ends[off[len(ends_f)] : off[len(ends_f) + 1]]
        body_f, hair_f = own_faces(f[k_], x)
        ends_f.append(hair_f)
        q["indices"] = w_.accessor(body_f.astype("uint32").ravel(), "SCALAR", 34963)
    KF = [f[k_] for (_, _, f), k_ in zip(MS, KF)]
    # crumpled spots of the generated surface show as black slivers
    all_ = np.concatenate([f + a for f, a in zip(KF, start)])
    by_face, bare = np.zeros((2, len(all_v := np.concatenate(NP))), bool)
    if len(face_front):
        way_ = cKDTree(face_front).query(U, workers=8)[0]
        skin_ = (way_ < 0.040) & (U[:, 1] < gv[z["eyes"]][:, 1].mean()) & ~HU & ~EAR & ~garment
        for a, r, k in zip(start, reg, range(len(MS))):
            by_face[a : a + len(r)][r] = (skin_ & (way_ < 0.025))[off[k] : off[k + 1]]
            bare[a : a + len(r)][r] = skin_[off[k] : off[k + 1]]
    y, moved = creases.smooth_out(all_v, all_, by_face)
    covered = None
    if len(face_front):
        size = np.cumsum([0] + [d["accessors"][q["attributes"]["POSITION"]]["count"] for q in face_parts])
        covered = creases.under(y, photo_face, np.concatenate([accessor(d, b, q["indices"]).reshape(-1, 3).astype(int) + a for q, a in zip(face_parts, size)]))
    y, evened = creases.even_out(y, all_, bare, covered)
    moved |= evened
    touched = np.zeros(len(y), bool)
    touched[all_[moved[all_].any(1)]] = True
    old_ = np.concatenate(turned)
    nn_ = np.where(touched[:, None], creases.normals(y, all_, old_), old_)
    NP = np.split(y, start[1:-1])
    for (q, _, _), y, n_ in zip(MS, NP, np.split(nn_, start[1:-1])):
        q["attributes"]["POSITION"] = w_.accessor(y.astype("float32"), "VEC3", 34962, True)
        q["attributes"]["NORMAL"] = w_.accessor(n_.astype("float32"), "VEC3", 34962)
    if glints or roomed:
        for (q, _, _), u_ in zip(MS, uvs):
            q["attributes"]["TEXCOORD_0"] = w_.accessor(u_.astype("float32"), "VEC2", 34962)
    rep["crumpled_points_smoothed"] = int(moved.sum())
    rep["lumpy_skin_evened"] = int(evened.sum())
    rep["stretched_old_hair_removed"] = nst
    rep["old_hair_before_the_face_removed"] = nsh
    tx = w_.png(Image.fromarray((AT * 255).round().clip(0, 255).astype("u1")))
    mt = len(d["materials"])
    d["materials"].append(
        {
            "name": "photo_hair",
            "doubleSided": length is not None,  # between the cheek and long hair the inside of the hair on the other side shows
            "pbrMetallicRoughness": {"baseColorTexture": {"index": tx}, "metallicFactor": 0, "roughnessFactor": 0.9},
            "extensions": {"KHR_materials_specular": {"specularFactor": 0.25}},
        }
    )

    # the hair follows the same bones as the surface it grows from: at the nape the skin moves with the neck, not with the head alone
    joints = np.linalg.inv(accessor(d, b, d["skins"][0]["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1).astype("f8"))[:, :3, 3]
    rep["lies_on_the_shoulders"] = bool(lies_on_the_shoulders(sv[:, 1].min(), joints))
    HW = BW[HU] if rep["lies_on_the_shoulders"] else hang_from(BW[HU], hj)
    ub = np.flatnonzero(HW.max(0) > 0)
    dw_, jw_ = cKDTree(U[HU]).query(sv, k=12, workers=8)
    dw_ = 1 / (dw_ + 0.002)
    SW = (HW[:, ub][jw_] * dw_[..., None]).sum(1) / dw_.sum(1)[:, None]
    for _ in range(4):
        SW = 0.5 * SW + 0.5 * (AD @ SW) / dg
    top4, SQ = four_bones(SW)
    SJ = np.where(SQ > 0, ub[top4], 0)

    def prim(v, n, uv, f, row):
        J = SJ[row].astype("uint16")
        Q = SQ[row].astype("float32")
        return {
            "attributes": {
                "POSITION": w_.accessor(v.astype("float32"), "VEC3", 34962, True),
                "NORMAL": w_.accessor(unit(n).astype("float32"), "VEC3", 34962),
                "TEXCOORD_0": w_.accessor(uv.astype("float32"), "VEC2", 34962),
                "JOINTS_0": w_.accessor(J, "VEC4", 34962),
                "WEIGHTS_0": w_.accessor(Q, "VEC4", 34962),
            },
            "indices": w_.accessor(f.astype("uint32").ravel(), "SCALAR", 34963),
            "material": mt,
        }

    bf = np.arange(nq)[:, None] * 4 + np.array([0, 1, 2, 0, 2, 3])
    PR = [prim(locks_v[sq].reshape(-1, 3), locks_n[sq].reshape(-1, 3), qu[:nq].reshape(-1, 2), bf.reshape(-1, 3), sq.ravel())]
    if nf:
        PR.append(prim(floor_p[floor_q].reshape(-1, 3), floor_n[floor_q].reshape(-1, 3), qu[nq:].reshape(-1, 2), bf[:nf].reshape(-1, 3), cKDTree(sv).query(floor_p[floor_q].reshape(-1, 3))[1]))
    # --- small holes that the generator left in the skin of the head are closed with flat pieces in the colour of their edge
    VC = np.concatenate([y for y in NP])
    of_ = np.cumsum([0] + [len(y) for y in NP])
    FC = np.concatenate([f + o for (_, _, f), o in zip(MS, of_)])
    _, wi = np.unique(np.round(np.concatenate([v for _, v, _ in MS]), 6), axis=0, return_inverse=True)
    wi = wi.ravel()
    e_ = np.concatenate([FC[:, [0, 1]], FC[:, [1, 2]], FC[:, [2, 0]]])
    we = wi[e_]
    ok_ = we[:, 0] != we[:, 1]
    e_, we = e_[ok_], we[ok_]
    nw = int(wi.max()) + 1
    ke = we[:, 0].astype("i8") * nw + we[:, 1]
    kr_ = we[:, 1].astype("i8") * nw + we[:, 0]
    op = ~np.isin(ke, kr_)
    nx = {}
    for (a, b_), (c0, c1) in zip(we[op], e_[op]):
        nx.setdefault(int(b_), []).append((int(a), int(c1)))
    hair_ = np.concatenate([x for x in HV])
    seen = set()
    LP = []
    chin_ = gv[z["chin_region"]][:, 1].min() - 0.03
    for s0 in list(nx):
        if s0 in seen or len(nx[s0]) != 1:
            continue
        c_ = s0
        L = []
        while c_ in nx and len(nx[c_]) == 1 and len(L) < 40:
            L.append(nx[c_][0][1])
            seen.add(c_)
            c_ = nx[c_][0][0]
            if c_ == s0:
                break
        if c_ != s0 or len(L) < 3:
            continue
        X = VC[L]
        if np.linalg.norm(X - np.roll(X, 1, 0), axis=1).sum() < 0.035 and X[:, 1].min() > chin_ and hair_[L].mean() < 0.3:
            LP.append(L)
    rep["small_skin_holes_closed"] = len(LP)
    ln_ = KF[0][cKDTree(U[EAR]).query(NP[0][KF[0]].mean(1), workers=8)[0] < 0.012] if EAR.any() else KF[0][:0]
    rep["ear_lining_triangles"] = len(ln_)
    cap_ = np.zeros(len(VC), bool)
    for k, r in enumerate(reg):
        cap_[of_[k] : of_[k + 1]][r] = cap[off[k] : off[k + 1]]
    rims = e_[op]
    rims = rims[cap_[rims].any(1) & (VC[rims][:, :, 1] > gv[z["eyes"]][:, 1].mean()).all(1)]
    strips, strips_ = up_to_the_head(rims, VC, photo_face, face_normals)
    rep["cap_joined_to_the_head"] = len(strips) // 4
    if LP or len(ln_) or len(strips):
        cat = lambda k: np.concatenate([accessor(d, b, q["attributes"][k]).astype("f8") for q, _, _ in MS])
        uvc, nc = cat("TEXCOORD_0"), cat("NORMAL")
        ks_ = [k for k in MS[0][0]["attributes"] if k[:6] in ("JOINTS", "WEIGHT")]
        at = {k: [] for k in ks_}
        pp, nn_, uu = [], [], []
        sk_c = {k: np.concatenate([accessor(d, b, q["attributes"][k]) for q, _, _ in MS]) for k in ks_}
        c_ = TX[np.clip((uvc[:, 1] * th_).astype(int), 0, th_ - 1), np.clip((uvc[:, 0] * tw_).astype(int), 0, tw_ - 1)]
        for L in LP:
            L = np.array(L)
            like_ = uvc[ear_paint.like_around(VC, c_, VC[L].mean(0))]
            M_ = np.roll(L, -1)
            ce = VC[L].mean(0)
            n0 = unit(nc[L].mean(0))
            for a, b_ in zip(L, M_):
                tr = np.array([VC[a], VC[b_], ce])
                if np.cross(tr[1] - tr[0], tr[2] - tr[0]) @ n0 < 0:
                    tr = tr[[1, 0, 2]]
                    a, b_ = b_, a
                pp.append(tr)
                nn_.append([nc[a], nc[b_], n0])
                uu.append([like_] * 3)
                for k in ks_:
                    at[k].append(sk_c[k][[a, b_, a]])
        if len(ln_):  # the ear is a thin shell: a lining 0.3 mm behind it, so that it is not see-through from behind
            y = NP[0]
            back_, turned_, r_ = creases.lining(y, ln_, nc[: len(y)], 0.0003)
            pp.extend(back_.reshape(-1, 3, 3))
            nn_.extend(turned_.reshape(-1, 3, 3))
            uu.extend(uvc[r_].reshape(-1, 3, 2))
            for k in ks_:
                at[k].append(sk_c[k][r_])
        if len(strips):
            pp.extend(strips)
            nn_.extend(nc[strips_])  # shaded like the peak they continue
            uu.extend(uvc[strips_])
            for k in ks_:
                at[k].append(sk_c[k][strips_.ravel()])
        pp = np.concatenate(pp)
        A_ = {
            "POSITION": w_.accessor(pp.astype("float32"), "VEC3", 34962, True),
            "NORMAL": w_.accessor(unit(np.concatenate(nn_)).astype("float32"), "VEC3", 34962),
            "TEXCOORD_0": w_.accessor(np.concatenate(uu).astype("float32"), "VEC2", 34962),
        }
        for k in ks_:
            x = np.concatenate(at[k])
            A_[k] = w_.accessor(x.astype("uint16") if k[0] == "J" else x.astype("float32"), "VEC4", 34962)
        PR.append({"attributes": A_, "indices": w_.accessor(np.arange(len(pp)).astype("uint32"), "SCALAR", 34963), "material": MS[0][0]["material"]})
    for (q, _, _), f in zip(MS, ends_f):
        if len(f):
            PR.append({"attributes": dict(q["attributes"]), "indices": w_.accessor(f.astype("uint32").ravel(), "SCALAR", 34963), "material": hair_material(d, q["material"])})
    PR.append(prim(SV, SNn, SU, SF, np.tile(np.repeat(sq[qi, bb.argmax(1)], M * 2), 2)))
    en = next(i for i, x in enumerate(d["nodes"]) if x.get("mesh") == len(d["meshes"]) - 1)
    d["meshes"].append({"name": "photo_hair", "primitives": PR})
    d["nodes"].append({"name": "photo_hair", "mesh": len(d["meshes"]) - 1, "skin": d["nodes"][en]["skin"]})
    for sc in d["scenes"]:
        if en in sc["nodes"]:
            sc["nodes"].append(len(d["nodes"]) - 1)
    par = [x for x in d["nodes"] if en in x.get("children", [])]
    if par:
        par[0]["children"].append(len(d["nodes"]) - 1)
    d["extensionsUsed"] = sorted(set(d.get("extensionsUsed", [])) | {"KHR_materials_specular"})
    w_.save(out)
    return rep
