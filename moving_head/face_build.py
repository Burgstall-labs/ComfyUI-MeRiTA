"""Replace the face region of an animated GLB with the fitted GNM head: geometry, motion and textures.

Writes face.npz, the textures and face_report.json into the work folder; export_face.py turns them into a GLB."""

import json

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import lsq_linear
from scipy.sparse import coo_matrix, diags
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rn

from . import gnm, gumline, iris, jaw, lids, lip_colour, photo_extend, portrait_hair, seam
from .clip_fit import TONGUE
from .glb_edit import accessor, image, load
from .mouth_light import wall_colour
from .neck import code, distance
from .raster import raster, tex

TEETH_BOTTOM = 0.86  # where the edge of the upper front teeth is in the open mouth of OPEN_MOUTH, as a share of the opening from the lower lip up


def between_eyes(points, left, right):
    """share (N) of the points between an eye and the bridge of the nose. In a side picture the lashes and the eye itself cover them,
    so the front picture is the better source although it sees them at a low angle. left, right: the middles of the irises"""
    s = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))
    gap = np.linalg.norm(right - left)
    share = np.zeros(len(points))
    for eye, other in ((left, right), (right, left)):
        inward = (points - eye) @ (other - eye) / gap
        share = np.maximum(share, s(inward / (0.08 * gap)) * s((0.45 - np.linalg.norm(points - eye, axis=1) / gap) / 0.1))
    return share


def garment_surface(vertices, faces, colours, shoulders, skin):
    """vertices (N) that belong to the garment: they have the colour of the shoulders and are connected to them through that colour.
    shoulders: vertices that show the garment, if it covers them; skin: colours (M, 3) of the bare skin"""
    rng = np.random.default_rng(0)
    pick = lambda a: a[rng.choice(len(a), min(len(a), 4000), replace=False)]
    if min(shoulders.sum(), len(skin)) < 100:
        return np.zeros(len(vertices), bool)
    c = code(colours)
    cloth = distance(pick(c[shoulders]), c) < 0.5 * distance(pick(code(skin)), c)
    if cloth[shoulders].mean() < 0.5:
        return np.zeros(len(vertices), bool)
    same = np.unique(np.round(vertices * 1e5).astype(np.int64), axis=0, return_inverse=True)[1].ravel()  # the vertices are doubled along texture seams
    e = faces[cloth[faces].all(1)]
    e = same[np.concatenate((e[:, :2], e[:, 1:]))]
    n = same.max() + 1
    part = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (n, n)), directed=False)[1][same]
    share = np.bincount(part, weights=shoulders & cloth, minlength=n) / max((shoulders & cloth).sum(), 1)
    return cloth & (share[part] > 0.05)


def build_face(
    src, folder, models, portraits=None, tied=None, photo_fit=None, drive=None, frames_in_clip=None, mouth_row=None, smooth=0.6, arch=0.92, lids_of_actor=None
):
    """src: animated GLB; folder: work folder with char.npz, fit.npz and groups.npz; portraits, tied: view name -> uint8 picture, as they are and with the hair tied back.
    drive: expression of every clip frame, relative to rest; rows after frames_in_clip are not part of the clip and are not smoothed.
    mouth_row: row with an open mouth that places the teeth.
    Without a drive only the wrapped head is written (first_wrap.npy)."""
    rep = {}

    def norm(x):
        return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)

    def sm(x):
        x = np.clip(x, 0, 1)
        return x * x * (3 - 2 * x)

    def vnorm(v, f):
        n = np.zeros_like(v)
        fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
        [np.add.at(n, f[:, k], fn) for k in range(3)]
        return norm(n)

    m = gnm.shape(models)
    F = m.triangles
    PH = portraits
    wrap_only = drive is None
    G = {k: v for k, v in np.load(folder + "/groups.npz").items()}
    fit = np.load(folder + "/fit.npz")
    c = np.load(folder + "/char.npz")
    if PH:
        ph = np.load(photo_fit)
        PHR, PHT, PHS = np.load(folder + "/fit.npz")["R"], np.load(folder + "/fit.npz")["t"], float(np.load(folder + "/fit.npz")["s"])
        PV = {str(n_): k_ for k_, n_ in enumerate(ph["names"])}
        PI = {n_: portraits[n_].astype("f4") / 255 for n_ in PV}

        def pview(n_, X_):
            p_ = ph["P"][PV[n_]]
            Y_ = ((X_ - PHT) @ PHR / PHS - ph["c0"]) @ Rn.from_rotvec(p_[:3]).as_matrix().T
            k_ = np.exp(p_[3]) / (1 - Y_[:, 2] / float(ph["D"]))
            return np.stack((Y_[:, 0] * k_ + p_[4], -Y_[:, 1] * k_ + p_[5]), 1), Y_[:, 2]

        def pdir(n_):
            return (PHR @ Rn.from_rotvec(ph["P"][PV[n_]][:3]).as_matrix().T)[:, 2]

        def psamp(n_, xy_, src_=None):
            # cv2.remap needs rows shorter than 32767, so sample as a padded 2D grid
            m_ = len(xy_)
            h_ = -(-m_ // 8192)
            g_ = np.zeros((h_ * 8192, 2), "f4")
            g_[:m_] = xy_
            g_ = g_.reshape(h_, 8192, 2)
            return np.clip(cv2.remap((src_ or PI)[n_], g_[..., 0], g_[..., 1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE), 0, 1).reshape(
                -1, 3
            )[:m_]

    s, R, t = float(fit["s"]), fit["R"], fit["t"]
    gv = fit["v"].copy()
    nv = len(gv)
    T = m()
    # ---- wrap the fitted head onto the generated surface; mouth and eyes follow their surroundings rigidly
    skin = G["skin"]
    e = np.unique(np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1), axis=0)
    A = coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(nv, nv)).tocsr()
    deg = np.maximum(np.asarray(A.sum(1)).ravel(), 1)
    off = np.zeros_like(gv)
    w = np.zeros(nv)
    ok = fit["dd"] < 0.006
    off[fit["face"][ok]] = (fit["q"] - gv[fit["face"]])[ok]
    w[fit["face"][ok]] = 0.5
    o = off.copy()
    for _ in range(120):
        o = w[:, None] * off + (1 - w[:, None]) * (A @ o) / deg[:, None]
    for grp, ref in (("mouth", G["mouth_sock"]), ("left_eye", None), ("right_eye", None)):
        if grp == "mouth":
            tgt = G["upper_teeth_and_gums"] | G["lower_teeth_and_gums"] | G["tongue"]
        else:
            tgt = G[grp]
            ref = G["eye_sockets"] & (np.linalg.norm(gv - gv[tgt].mean(0), axis=1) < 0.03)
        o[tgt] = o[ref].mean(0)
        rep["shift_mm_" + grp] = (o[ref].mean(0) * 1000).round(2).tolist()
    # lids keep their native relation to the eyeball: the eye area moves as one piece and blends into the wrap
    ox = gnm.shape(models, gnm.SHAPE_OPENXR)
    oz = lambda e_: ox(None, e_)
    eb = np.array([float(n_.startswith("eyes_closed")) for n_ in ox.expression_names])
    BL = s * (oz(eb) - oz(eb * 0)) @ R.T
    for eye in ("left_eye", "right_eye"):
        ds = cKDTree(gv[G[eye] & G["eye_interiors"]]).query(gv)[0]
        we = (1 - sm((ds - 0.006) / 0.012))[:, None] * skin[:, None]
        o = o * (1 - we) + o[G[eye]].mean(0) * we
    gw = gv + o
    # lips meet in the neutral pose as they do in the GNM template
    UL, LL = [np.flatnonzero(G[k] & ~G["mouth_sock"]) for k in ("upper_lip", "lower_lip")]
    du, ju = cKDTree(T[LL]).query(T[UL])
    pr = du < 0.0012
    pu_, pl = UL[pr], LL[ju[pr]]
    tg = s * (T[pu_] - T[pl]) @ R.T
    rep["lip_pairs"] = int(pr.sum())
    rep["lip_gap_before_mm"] = round(float(np.median((gw[pu_] - gw[pl] - tg)[:, 1]) * 1000), 2)
    soft = G["upper_teeth_and_gums"] | G["lower_teeth_and_gums"] | G["tongue"] | G["eyes"]
    for _ in range(4):
        ga = gw[pu_] - gw[pl] - tg
        cc_ = np.zeros_like(gw)
        cw = np.zeros(nv)
        np.add.at(cc_, pu_, -ga / 2)
        np.add.at(cc_, pl, ga / 2)
        np.add.at(cw, pu_, 1)
        np.add.at(cw, pl, 1)
        fx = cw > 0
        cc_[fx] /= cw[fx, None]
        q0 = cc_.copy()
        for _ in range(60):
            q0 = np.where(fx[:, None], cc_, 0.93 * (A @ q0) / deg[:, None])
        q0[soft] = 0
        gw = gw + q0
    rep["lip_gap_after_mm"] = round(float(np.median((gw[pu_] - gw[pl] - tg)[:, 1]) * 1000), 2)
    # turn each eyeball so that its iris is where the portrait shows it
    iris_r = []
    for e_, eye in enumerate(("left_eye", "right_eye")):
        a_ = G[eye] & G["scleras"]
        so = np.linalg.lstsq(np.c_[2 * gw[a_], np.ones(a_.sum())], (gw[a_] ** 2).sum(1), rcond=None)[0][:3]
        if PH:
            to_front = lambda X_: pview("front", X_)[0]
            v0 = gw[G[eye] & G["irises"]].mean(0) - so
            Q = iris.aim(so, v0, ph["iris"][e_][:2], to_front)
            gw[G[eye]] = (gw[G[eye]] - so) @ Q.T + so
            iris_r.append(iris.radius(ph["iris"][e_], so + Q @ v0, to_front, s))
            rep["turn_deg_" + eye] = round(float(np.degrees(np.arccos(np.clip((np.trace(Q) - 1) / 2, -1, 1)))), 1)
        rr_ = np.linalg.norm(gw[a_] - so, axis=1).mean()
        lid = np.flatnonzero(G["skin_exterior"] & (np.linalg.norm(gw - so, axis=1) < rr_ + 0.006) & (gw[:, 2] > so[2]))
        rep["lid_clearance_mm_" + eye] = [round(float((np.linalg.norm(gw[lid] + x_ * BL[lid] - so, axis=1) - rr_).min() * 1000), 2) for x_ in (0, 0.5, 1)]
    if PH:
        rep["iris_radius_mm"] = np.round(np.array(iris_r) * 1000, 2).tolist()
    # ---- patch = face mask plus every skin island it encloses (lip rims, mouth, eye sockets)
    hm = G["hockey_mask"] & skin
    es = e[skin[e].all(1) & ~hm[e].any(1)]
    _, lab = connected_components(coo_matrix((np.ones(len(es)), (es[:, 0], es[:, 1])), shape=(nv, nv)), directed=False)
    rest = skin & ~hm
    big = np.bincount(lab[rest]).argmax()
    outside = rest & (lab == big)
    patch = skin & ~outside
    Fp = F[patch[F].all(1)]
    be = np.sort(np.concatenate([Fp[:, [0, 1]], Fp[:, [1, 2]], Fp[:, [2, 0]]]), 1)
    ue, ct = np.unique(be, axis=0, return_counts=True)
    bv = np.unique(ue[ct == 1])
    nbr = np.asarray(A[bv] @ outside.astype(float)).ravel() > 0
    bv = bv[nbr]
    bed = ue[ct == 1]
    bed = bed[np.isin(bed, bv).all(1)]
    bkd = cKDTree(np.concatenate([gw[bed[:, 0]] * (1 - t_) + gw[bed[:, 1]] * t_ for t_ in np.linspace(0, 1, 17)]))
    rep["border_edges"] = int(len(bed))
    bdg = bkd.query(gw)[0]
    rep["patch_vertices"] = int(patch.sum())
    rep["outer_border"] = int(len(bv))
    gn = vnorm(gw, F)
    # ---- cut the generated face
    cv, cf, cN, cuv = c["v"], c["f"], c["N"], c["uv"]
    near = cKDTree(gw[patch]).query(cv)[0]
    bd = bkd.query(cv)[0]
    front = cv[:, 2] > gw[patch & G["skin_exterior"]][:, 2].min() - 0.004
    # ---- seam: bend the face onto the generated skin near its border and continue it underneath as a skirt, so no gap can open
    skx = skin & G["skin_exterior"]
    sgb = np.where(patch, bdg, -bdg)
    d0_, b0_ = load(src)
    kc_ = tex(np.asarray(image(d0_, b0_).convert("RGB")).astype("f4") / 255, cuv).sum(1)
    okc = kc_ > 0.55 * np.median(kc_[(near < 0.003) & (bd > 0.02)])
    band = np.flatnonzero(skx & (sgb < 0.026) & (sgb > -0.024))
    hv = np.flatnonzero((cKDTree(gw[band]).query(cv)[0] < 0.009) & okc)
    Dq, Iq = cKDTree(cv[hv]).query(gw[band], k=64, distance_upper_bound=0.008, workers=8)
    vq = np.isfinite(Dq)
    Iq = hv[np.where(vq, Iq, 0)]
    rl = cv[Iq] - gw[band][:, None]
    hq = (rl * gn[band][:, None]).sum(-1)
    lat = np.sqrt(np.maximum((rl**2).sum(-1) - hq**2, 0))
    vq &= ((cN[Iq] * gn[band][:, None]).sum(-1) > 0.35) & (lat < 0.0024) & (np.abs(hq) < 0.006)
    hm1 = np.where(vq, hq, -9).max(1)
    tp = vq & (hq > hm1[:, None] - 0.0008)
    ms = tp.sum(1) > 2
    tgt = np.where(ms, (hq * tp).sum(1) / np.maximum(tp.sum(1), 1), 0) * sm((0.026 - sgb[band]) / 0.019)
    Ab = A.tocsr()[band].astype(float)
    Abb = Ab[:, band]
    L_ = diags(np.asarray(Abb.sum(1)).ravel()) - Abb
    ins = np.asarray(Ab @ ((sgb >= 0.026) & skx).astype(float)).ravel()
    dsp = spsolve((diags(ms.astype(float) + 4 * (ins > 0) + 1e-4) + 1.2 * L_).tocsc(), ms * tgt)
    hid = cKDTree(gw[band[ms]]).query(gw[band])[0]
    dsp -= 0.0015 * sm((hid - 0.002) / 0.004) * (sgb[band] < 0)
    gw[band] += gn[band] * dsp[:, None]
    gn = vnorm(gw, F)
    # where the generated skin dips, at the lobe of the ear or behind the jaw, the hem would come through it
    hem = np.flatnonzero(skx & (sgb < 0) & (sgb > -0.022))
    skin_ = np.flatnonzero(cKDTree(gw[hem]).query(cv)[0] < 0.009)
    hem_ = np.isin(np.arange(nv), hem)
    deep = seam.tuck_faces(gw, gn, seam.DEPTH * sm(-sgb / 0.003), F[hem_[F].all(1)], cv[skin_], cN[skin_])
    rep["hem_tucked_mm_p95_max"] = (np.percentile(deep[hem], (95, 100)) * 1000).round(2).tolist()
    for _ in range(3):  # together with its neighbours
        deep[hem] = np.maximum(deep[hem], np.asarray(A[hem] @ deep).ravel() / np.maximum(np.asarray(A[hem].sum(1)).ravel(), 1))
    gw -= gn * deep[:, None]
    gn = vnorm(gw, F)
    ear0 = np.zeros(nv, bool)
    [np.logical_or(ear0, G[k_], out=ear0) for k_ in G if k_ == "ears"]
    okv = skx & (sgb > -0.018) & (~ear0 | (sgb > -0.004))
    FM = patch[F].all(1) | (okv[F].all(1) & (~patch[F]).any(1))
    Fp = F[FM]
    bdg = sgb
    bkd = cKDTree(np.concatenate([gw[bed[:, 0]] * (1 - t_) + gw[bed[:, 1]] * t_ for t_ in np.linspace(0, 1, 17)]))
    bd = bkd.query(cv)[0]
    near = cKDTree(gw[patch]).query(cv)[0]
    rep.update(
        skirt_faces=int(FM.sum() - patch[F].all(1).sum()),
        conform_mm_median_p95_max=(np.percentile(np.abs(dsp[(np.abs(sgb[band]) < 0.006)]), (50, 95, 100)) * 1000).round(2).tolist(),
        border_measured=round(float(ms[np.abs(sgb[band]) < 0.006].mean()), 3),
    )
    if wrap_only:
        np.save(folder + "/first_wrap.npy", gw)
        return rep
    sk0 = np.flatnonzero(skin & G["skin_exterior"])
    nn = sk0[cKDTree(gw[sk0]).query(cv)[1]]
    zone = cKDTree(np.concatenate([gw[G["eye_interiors"]], gw[(G["upper_lip"] | G["lower_lip"])]])).query(cv)[0] < 0.012
    cut = patch[nn] & (near < np.where(zone, 0.020, 0.004)) & (bd > 0.003) & front
    # the generated head has a second shell under the skin: remove everything below the new face
    shell = patch[nn] & (near < 0.040) & (bd > 0.003) & (((cv - gw[nn]) * gn[nn]).sum(1) < -0.0005)
    shell |= (bd > 0.003) & (cKDTree(gw[G["mouth_sock"] | G["upper_teeth_and_gums"] | G["lower_teeth_and_gums"] | G["tongue"]]).query(cv)[0] < 0.012)
    wrong = (
        (cKDTree(gw[sk0]).query(cv)[0] < 0.012)
        & (((cv - gw[nn]) * gn[nn]).sum(1) < 0.0012)
        & ((cN * gn[nn]).sum(1) < -0.05)
        & (patch[nn] | (bd < 0.007))
    )
    rep["inward_facing_vertices_cut"] = int(wrong.sum())
    shell |= wrong
    cut |= shell
    rep["inner_shell_vertices_cut"] = int(shell.sum())
    kf = ~cut[cf].all(1)
    ear_ = np.zeros(nv, bool)
    [np.logical_or(ear_, G[k_], out=ear_) for k_ in G if k_ == "ears"]
    fc_ = cv[cf].mean(1)
    fn_ = norm(np.cross(cv[cf[:, 1]] - cv[cf[:, 0]], cv[cf[:, 2]] - cv[cf[:, 0]]))
    fd_, fj_ = cKDTree(gw[sk0]).query(fc_)
    fj_ = sk0[fj_]
    inw = (
        ((fn_ * gn[fj_]).sum(1) < -0.25)
        & (np.abs(((fc_ - gw[fj_]) * gn[fj_]).sum(1)) < 0.005)
        & (fd_ < 0.012)
        & (bkd.query(fc_)[0] < 0.02)
        & ~ear_[fj_]
    )
    kf &= ~inw
    rep["inward_faces_removed"] = int(inw.sum())
    wl = np.unique(np.round(cv, 6), axis=0, return_inverse=True)[1].ravel()
    wf = wl[cf[kf]]
    n = wl.max() + 1
    lb = connected_components(
        coo_matrix((np.ones(2 * len(wf)), (np.r_[wf[:, 0], wf[:, 1]], np.r_[wf[:, 1], wf[:, 2]])), shape=(n, n)), directed=False
    )[1]
    fl = lb[wf[:, 0]]
    cnt = np.bincount(fl, minlength=lb.max() + 1)
    mind = np.full(lb.max() + 1, 9.0)
    np.minimum.at(mind, lb[wl], np.where(near < 0.03, bd, 0))
    loose = (cnt[fl] < 1500) & (mind[fl] > 0.003)
    kf[np.flatnonzero(kf)[loose]] = False
    whole = seam.mend(wl[cf], kf, patch[fj_])
    rep["hole_triangles_put_back"] = int((whole & ~kf).sum())
    kf = whole
    ki = np.flatnonzero(kf)
    rep["cut_faces"] = int((~kf).sum())
    rep["loose_faces_removed"] = int(loose.sum())
    # ---- expression of the clip, relative to its own neutral start
    # Smoothing in time takes the tracker's jitter away, but must not mix an open and a closed mouth: a closure (m, b, p) lasts 1-3 frames.
    # So a neighbour frame counts less the more its lip opening differs. The opening is measured on the GNM template, in mm, not on the character
    UE = np.stack([m(None, np.eye(383)[k]) - T for k in range(383)], -1)

    def smooth_exp(e_, sig, mm=2.0):
        u_, l_ = (np.flatnonzero(G[k_] & G["skin_exterior"]) for k_ in ("upper_lip", "lower_lip"))
        d_, j_ = cKDTree(T[l_]).query(T[u_])
        x_ = np.abs(T[u_, 0] - T[u_, 0].mean()) < 0.008
        q_ = np.flatnonzero(x_ & (d_ < np.percentile(d_[x_], 15)))
        a_, b_ = u_[q_], l_[j_[q_]]
        B_ = UE[:, 1]
        o_ = ((T[a_, 1] - T[b_, 1]).mean() + e_ @ (B_[a_] - B_[b_]).mean(0)) * 1000
        r_ = int(np.ceil(4 * sig))
        n_ = len(e_)
        k_ = np.arange(-r_, r_ + 1)
        i_ = np.clip(np.arange(n_)[:, None] + k_, 0, n_ - 1)
        w_ = np.exp(-(k_**2) / (2 * sig**2))[None] * np.exp(-((o_[i_] - o_[:, None]) ** 2) / (2 * mm**2))
        w_ /= w_.sum(1, keepdims=True)
        rep["lip_opening_template_mm"] = [round(float(v_), 1) for v_ in np.percentile(o_, (0, 5, 50, 95, 100))]
        return np.einsum("ij,ijk->ik", w_, e_[i_])

    ex = drive.astype("f8")
    nc = frames_in_clip or len(ex)
    ex[:nc] = smooth_exp(ex[:nc], smooth)
    used = np.flatnonzero(np.abs(ex).max(0) > 1e-4)
    BE = UE[..., used]
    BE = s * np.einsum("ab,nbk->nak", R, BE)
    Dg = np.einsum("nak,tk->tna", BE, ex[:, used]).reshape(len(ex), -1)

    # a thin lip keeps the same share of its height as the GNM template does in the same expression (offsets alone flatten it too much)
    def lip_keep(D_):
        D3 = D_.reshape(len(ex), -1, 3)
        U_ = G["upper_lip"] & G["skin_exterior"]
        m_ = gw[U_][:, 0].mean()
        kc_ = U_ & (np.abs(gw[:, 0] - m_) < 0.007)
        hh_ = lambda v: np.ptp(v[kc_][:, 1])
        Tr = T @ R.T * s
        h0, t0_ = hh_(gw), hh_(Tr)
        rt = np.array([hh_(Tr + q_) / t0_ for q_ in D3])
        rm = np.array([hh_(gw + q_) / h0 for q_ in D3])
        dl = np.maximum(rt - rm, 0)
        # 0 on the upper lip line, 1 on the inner edge, per column; inside the mouth it fades over 6 mm
        iu_ = np.flatnonzero(U_)
        xs = gw[iu_, 0]
        lo_ = np.array([gw[iu_][np.abs(xs - x_) < 0.003][:, 1].min() for x_ in xs])
        hi_ = np.array([gw[iu_][np.abs(xs - x_) < 0.003][:, 1].max() for x_ in xs])
        w_ = np.zeros(nv)
        loc = (hi_ - lo_) / h0
        w_[iu_] = np.clip((hi_ - gw[iu_, 1]) / np.maximum(hi_ - lo_, 1e-4), 0, 1) * np.minimum(loc, 1.2)
        so_ = np.flatnonzero(G["mouth_sock"])
        dd_, jj_ = cKDTree(gw[iu_]).query(gw[so_])
        low = np.flatnonzero(G["lower_lip"])
        dlo = cKDTree(gw[low]).query(gw[so_])[0]
        w_[so_] = w_[iu_[jj_]] * (1 - sm(dd_ / 0.006)) * (dd_ < dlo)
        rep["upper_lip_share_template_model_min"] = [round(float(rt.min()), 2), round(float(rm.min()), 2)]
        D3 = D3.copy()
        D3[:, :, 1] -= dl[:, None] * h0 * w_[None]
        return D3.reshape(len(ex), -1)

    Dg = lip_keep(Dg)
    if mouth_row is not None:
        t_ = mouth_row
        gs = gw + Dg.reshape(len(ex), -1, 3)[t_]
        mx_ = gs[G["upper_lip"]][:, 0].mean()
        cn = np.abs(gs[:, 0] - mx_) < 0.12 * np.ptp(gs[G["upper_lip"] | G["lower_lip"]][:, 0])
        iu_ = gs[G["upper_lip"] & ~G["mouth_sock"] & cn][:, 1].min()
        il_ = gs[G["lower_lip"] & ~G["mouth_sock"] & cn][:, 1].max()
        ut = G["upper_teeth_and_gums"]
        tth = gs[ut & G["teeth"] & (np.abs(gs[:, 0] - mx_) < 0.004)]
        tth = tth[tth[:, 2] > np.percentile(tth[:, 2], 70)]
        low = tth[:, 1].min()
        want = iu_ - TEETH_BOTTOM * (iu_ - il_)
        mvt = float(np.clip(want - low, -0.004, 0.004))
        # crown of the central incisors from the fitted gum line; the teeth sit where the clip shows them, with at most 2 mm of gum above the central teeth
        JF = gumline.fit(gw, F, G, T)
        gl0, low = gumline.visible(gw, F, G, JF[0])
        crown = gl0 - low
        goal = min(TEETH_BOTTOM * (iu_ - il_), 0.0105)
        sy_ = 1.0
        rep["crown_mm_before_goal"] = [round(crown * 1000, 1), round(goal * 1000, 1)]
        lown = gw[ut & G["teeth"] & (np.abs(gw[:, 0] - mx_) < 0.004)][:, 1].min()
        an_ = np.array([mx_, lown, np.percentile(gw[ut & G["teeth"] & (np.abs(gw[:, 0] - mx_) < 0.004)][:, 2], 95)])
        AW = arch
        GL = 0.0
        inn = ut | G["lower_teeth_and_gums"] | G["tongue"]  # the tongue lies between the lower teeth: it gets narrower with them
        gw[inn, 0] = mx_ + (gw[inn, 0] - mx_) * AW
        gw[ut & G["gums"], 1] += GL
        crown += GL
        rep["arch_width_mm"] = round(float(np.ptp(gw[ut & G["teeth"], 0]) * 1000), 1)
        mvt = float(np.clip(iu_ - min(TEETH_BOTTOM * (iu_ - il_), crown * sy_ + 0.0020) - low, -0.004, 0.004))
        rep["teeth_scale"] = round(sy_, 2)
        gw[ut] += [0, mvt, 0]
        gn = vnorm(gw, F)
        rep["teeth_shift_mm"] = round(mvt * 1000, 2)
        rep["model_lip_opening_mm"] = round((iu_ - il_) * 1000, 2)
        rep["upper_teeth_bottom_frac_after"] = round(float((iu_ - tth[:, 1].min() - mvt) / (iu_ - il_)), 2)
        # the lip of the clip rises as far as the teeth of the person in the clip are long; on these teeth it would bare the gum
        D3 = Dg.reshape(len(ex), -1, 3)
        D3[:nc], lowered = gumline.cover(D3[:nc], gw, G, np.array([mx_, gl0 + mvt, an_[2]]), R, s)
        rep["upper_lip_brought_down"] = dict(frames=int((lowered > 1e-4).sum()), most_mm=round(float(lowered.max() * 1000), 1))
    if mouth_row is not None:  # the row that places the teeth keeps the opening of the model
        middle = np.abs(T[:, 0] - T[G["upper_lip"], 0].mean()) < 0.012
        bones = dict(
            chin=G["chin_region"] & G["skin_exterior"] & middle,
            ears=G["ears"] & G["skin_exterior"],
            lower_teeth=G["lower_teeth_and_gums"],
            crowns=G["lower_teeth_and_gums"] & G["teeth"],
            tongue=G["tongue"],
            lower_lip=G["lower_lip"],
        )
        shut = jaw.bite(gw, G, R, s)  # before the jaw moves them: closed teeth overlap
        gw += shut
        rep["lower_front_teeth_raised_mm"] = round(float(np.linalg.norm(shut, axis=1).max() * 1000), 2)
        D3 = Dg.reshape(len(ex), -1, 3)
        drop = oz(np.array([float(n_ == "jaw_drop") for n_ in ox.expression_names])) - oz(eb * 0)
        own = (used >= TONGUE.start) & (used < TONGUE.stop)  # what the tongue does by itself; the jaw carries it
        lick = np.einsum("nak,tk->tna", BE[G["tongue"]][:, :, own], ex[:nc][:, used[own]])
        D3[:nc], held = jaw.hold(D3[:nc], gw, bones, jaw.carried(drop, bones["chin"]), R, s, lick)
        rep["jaw_brought_back"] = dict(frames=int((held > 1e-3).sum()), most_mm=round(float(held.max() * 1000), 1))
    if lids_of_actor is not None:  # each eye is as far open as the actor's, as a share of its own resting opening
        D3 = Dg.reshape(len(ex), -1, 3)
        eyes_ = lids.sides(T, G)
        closed = np.stack([s * (oz(np.array([float(n_ == "eyes_closed_" + k_) for n_ in ox.expression_names])) - oz(eb * 0)) @ R.T for k_ in "lr"])
        open_ = lambda: np.array([lids.opening((gw + D3[:nc]) @ R / s, e_) for e_ in eyes_ if e_]) * 1000
        before = open_()
        lids.follow(D3[:nc], gw, eyes_, closed, R, s, lids.read(gaussian_filter1d(np.asarray(lids_of_actor, float), smooth, axis=0, mode="nearest")))
        after = open_()
        rep["eye_opening_rest_mm"] = [round(float(lids.opening(gw @ R / s, e_) * 1000), 2) for e_ in eyes_ if e_]
        rep["eyes_shut_frames_before_after"] = [[int((a_ < 0).sum()), int((b_ < 0).sum())] for a_, b_ in zip(before, after)]
        rep["eye_opening_changed_mm_max"] = np.abs(after - before).max(1).round(1).tolist() if len(after) else None
    # a lip that the clip pulls back into the teeth comes forward onto them: the teeth keep the place they have behind the resting lips
    D3 = Dg.reshape(len(ex), -1, 3)
    before = D3[:, :, 2].copy()
    for part in (slice(0, nc), slice(nc, None)):  # the clip, and the row that places the teeth
        gumline.on_teeth(D3[part], gw, G, s)
    came = (D3[:, :, 2] - before).max(1)
    rep["lip_brought_onto_teeth"] = dict(frames=int((came > 1e-4).sum()), most_mm=round(float(came.max() * 1000), 1))
    U, Sv, Vt = np.linalg.svd(Dg, full_matrices=False)
    for K in range(4, 60):
        err = np.linalg.norm((Dg - (U[:, :K] * Sv[:K]) @ Vt[:K]).reshape(len(ex), -1, 3), axis=2).max()
        if err < 0.00015:
            break
    wt = U[:, :K] * Sv[:K]
    sc = np.abs(wt).max(0)
    wt /= sc
    MT = (Vt[:K] * sc[:, None]).reshape(K, nv, 3)
    rep.update(
        morph_targets=K,
        morph_max_error_mm=round(err * 1000, 3),
        face_motion_max_mm=round(float(np.linalg.norm(Dg.reshape(len(ex), -1, 3), axis=2)[:, patch].max() * 1000), 1),
    )
    # weights must stay in 0..1 (Blender and game engines clamp), so each signed component becomes two one-sided targets
    wt_s, MT_s = wt, MT
    sg = [(k_, s_) for k_ in range(K) for s_ in (1, -1) if (s_ * wt[:, k_]).max() > 1e-4]
    wt = np.stack([np.maximum(s_ * wt_s[:, k_], 0) for k_, s_ in sg], 1)
    MT = np.stack([s_ * MT_s[k_] for k_, s_ in sg])
    rep["one_sided_targets"] = len(sg)
    rep["one_sided_error_mm"] = round(float(np.abs(wt @ MT.reshape(len(sg), -1) - wt_s @ MT_s.reshape(K, -1)).max() * 1000), 5)
    OX = (
        np.stack([s * (oz(np.eye(len(ox.expression_names))[k_]) - oz(eb * 0)) @ R.T for k_ in range(len(ox.expression_names))])[:, patch]
        .reshape(len(ox.expression_names), -1)
        .T
    )
    Dp = Dg.reshape(len(ex), -1, 3)[:, patch].reshape(len(ex), -1)
    Q_, R_ = np.linalg.qr(OX)
    oe = []
    for f_ in range(0, len(ex), 6):
        r_ = lsq_linear(R_, Q_.T @ Dp[f_], bounds=(0, 1))
        oe.append(np.linalg.norm((Dp[f_] - OX @ r_.x).reshape(-1, 3), axis=1) * 1000)
    oe = np.stack(oe)
    rep["openxr68_error_mm_median_p95_max"] = [round(float(x_), 2) for x_ in (np.median(oe), np.percentile(oe, 95), oe.max())]
    # gums stay behind the lips over the whole clip: push back the gum that would come through, spread smoothly over the gum
    ug = G["upper_teeth_and_gums"] | G["lower_teeth_and_gums"]
    gi_ = np.flatnonzero(ug)
    lipx = np.flatnonzero(G["skin_exterior"] & (cKDTree(gw[G["upper_lip"] | G["lower_lip"]]).query(gw)[0] < 0.012))
    need = np.zeros(nv)
    thr = 0
    for t_ in range(len(wt)):
        a_ = gw + np.einsum("k,kna->na", wt[t_], MT)
        dd_, jj_ = cKDTree(a_[lipx][:, :2]).query(a_[gi_][:, :2], k=3)
        zl = (a_[lipx][:, 2][jj_] / np.maximum(dd_, 1e-5)).sum(1) / (1 / np.maximum(dd_, 1e-5)).sum(1)
        p_ = np.where(dd_[:, 0] < 0.002, a_[gi_][:, 2] - zl + 0.0010, 0)
        thr = max(thr, float(p_.max()) - 0.0010)
        need[gi_] = np.maximum(need[gi_], p_)
    rep["gum_through_lip_before_mm"] = round(thr * 1000, 2)
    jaws = [np.flatnonzero(G[k_ + "_teeth_and_gums"]) for k_ in ("upper", "lower")]

    def back(need_):
        p_ = np.zeros(nv)
        for j_ in jaws:
            p_[j_] = gumline.push_back(gw[j_], need_[j_])
        return p_

    pb = back(np.minimum(need, 0.004))
    gw[:, 2] -= pb
    # exact pass: draw every frame from the front and push back the gum and teeth that are still in front of the outer lip skin at the same pixel
    fs_ = F[np.isin(F, lipx).all(1)]
    ft_ = F[ug[F].all(1)]
    RP = 8000.0
    o_ = gw[lipx][:, :2].min(0) - 0.008
    W_, H_ = ((np.ptp(gw[lipx][:, :2], axis=0) + 0.016) * RP).astype(int)
    rep["lip_pierce_px_frames"] = []
    pb2 = np.zeros(nv)
    live = np.arange(len(wt))

    def pierce(t_):
        b_ = gw + np.einsum("k,kna->na", wt[t_], MT)
        out_ = []
        for f_ in (fs_, ft_):
            v_ = b_[f_]
            f_ = f_[np.cross(v_[:, 1] - v_[:, 0], v_[:, 2] - v_[:, 0])[:, 2] > 0]
            v_ = b_[f_]
            fid_, bc_ = raster((v_[:, :, :2] - o_) * RP, v_[:, :, 2], int(W_), int(H_))
            d_ = np.full(fid_.shape, -9.0)
            k_ = fid_ >= 0
            d_[k_] = (v_[fid_[k_]][:, :, 2] * bc_[k_]).sum(1)
            out_ += [d_]
        k_ = (out_[0] > -9) & (out_[1] > out_[0])
        return f_[fid_[k_]], (out_[1] - out_[0])[k_]

    for r_ in range(5):
        nd_ = np.zeros(nv)
        hit = []
        for t_ in live:
            q_, d_ = pierce(t_)
            if len(d_):
                hit.append(t_)
                [np.maximum.at(nd_, q_[:, c_], d_ + 0.0004) for c_ in range(3)]
        rep["lip_pierce_px_frames"].append(len(hit))
        if not hit:
            if len(live) == len(wt):
                break
            live = np.arange(len(wt))
            continue
        live = np.array(hit)
        p2 = back(nd_)
        gw[:, 2] -= p2
        pb2 += p2
    pb = pb + pb2
    rep["lip_pierce_pushed_mm_max"] = round(float(pb2.max() * 1000), 2)
    if mouth_row is not None:  # the resting tongue lies behind the lower front teeth, also after these have gone back
        far, way = jaw.seat(gw, bones, R, s)
        gw[G["tongue"]] += far * way
        rep["tongue_seated_back_mm"] = round(far * 1000, 2)
    gn = vnorm(gw, F)
    rep["gum_pushed_back_mm_max"] = round(float(pb.max() * 1000), 2)
    rep["tooth_pushed_back_mm_max"] = round(float(pb[G["teeth"]].max() * 1000), 2)
    # smooth gum line, baked into the texture of teeth and gums
    TF, TU = gumline.bake(gw, F, G, T, m.triangle_uvs, folder + "/teeth_albedo.png")
    rep["central_crown_height_width_mm"] = [
        round(x_ * 1000, 1)
        for x_ in (-np.subtract(*gumline.visible(gw, F, G, gumline.fit(gw, F, G, T)[0])[::-1]), gumline.crown(gumline.fit(gw, F, G, T)[0])[1])
    ]
    # remaining generated surface follows the nearest GNM skin, fading with distance
    sk = np.flatnonzero(skin & G["skin_exterior"])
    dd, j = cKDTree(gw[sk]).query(cv, k=4)
    iw = 1 / np.maximum(dd, 1e-4) ** 2
    iw /= iw.sum(1, keepdims=True)
    fade = sm((0.026 - dd[:, 0]) / 0.016)
    fade = (iw * fade[:, None]).astype("f4")
    follow = lambda rows: np.stack([np.einsum("nia,ni->na", M_[sk[j[rows]]], fade[rows]) for M_ in MT.astype("f4")])  # one target at a time: all at once takes gigabytes
    MB = follow(slice(None))
    # seat the cut edge exactly on the new skin and give both surfaces one normal field across the overlap
    XF = F[(skin & G["skin_exterior"])[F].all(1)]
    ov = np.flatnonzero(near < 0.008)
    ov = ov[dd[ov, 0] < 0.02]
    ci = cKDTree(gw[XF].mean(1)).query(cv[ov], k=16)[1]
    Pq = cv[ov][:, None]
    A0 = gw[XF[ci][:, :, 0]]
    E1 = gw[XF[ci][:, :, 1]] - A0
    E2 = gw[XF[ci][:, :, 2]] - A0
    rq = Pq - A0
    a11, a12, a22, b1_, b2_ = [(x * y).sum(-1) for x, y in ((E1, E1), (E1, E2), (E2, E2), (rq, E1), (rq, E2))]
    de = np.maximum(a11 * a22 - a12**2, 1e-20)
    u1 = np.clip((a22 * b1_ - a12 * b2_) / de, 0, 1)
    u2 = np.clip((a11 * b2_ - a12 * b1_) / de, 0, 1)
    us = np.maximum(u1 + u2, 1)
    u1 /= us
    u2 /= us
    cp = A0 + u1[..., None] * E1 + u2[..., None] * E2
    hh = np.linalg.norm(Pq - cp, axis=-1).argmin(1)
    ar_ = np.arange(len(ov))
    tr_ = XF[ci[ar_, hh]]
    bq = np.stack((1 - u1 - u2, u1, u2), -1)[ar_, hh]
    cp = cp[ar_, hh]
    nq = norm((gn[tr_] * bq[..., None]).sum(1))
    ht = ((cv[ov] - cp) * nq).sum(1)
    bo = bd[ov]
    inp = patch[nn[ov]] & ((cN[ov] * nq).sum(1) > 0.2) & (ht > -0.003)
    close = sm((0.004 - np.abs(ht)) / 0.0015)
    wq = sm((bo - 0.0008) / 0.0022) * close * inp
    wq = close * inp
    h2 = wq * (-0.0006 * sm(bo / 0.0015)) + (1 - wq) * ht
    cv2_ = cv.copy()
    cv2_[ov] += nq * (h2 - ht)[:, None]
    cN2 = cN.copy()
    mixn = ((1 - sm((0.010 - bo) / 0.010)) * close * inp)[:, None]
    cN2[ov] = norm(cN[ov] * (1 - mixn) + nq * mixn)
    kb = np.einsum("knia,ni->kna", MT[:, tr_], bq)
    cl = sm((0.006 - np.abs(ht)) / 0.003)[None, :, None]
    MB[:, ov] = kb * cl * fade[ov].sum(1)[None, :, None] + follow(ov) * (1 - cl)
    moved = np.linalg.norm(cv2_ - cv, axis=1) + np.linalg.norm(cN2 - cN, axis=1)
    used_ = np.unique(cf[ki])
    rep["seam_shift_mm_p95_max"] = [
        round(float(x_ * 1000), 2)
        for x_ in (np.percentile(np.linalg.norm(cv2_ - cv, axis=1)[used_][moved[used_] > 1e-6], 95), np.linalg.norm(cv2_ - cv, axis=1)[used_].max())
    ]
    mv = (np.linalg.norm(np.einsum("tk,kna->tna", wt[::4], MB), axis=2).max(0) > 5e-5) | (moved > 1e-7)
    # ---- bake the generated texture into the GNM face UVs (closest point on the visible generated surface)
    d, b = load(src)
    prim = d["meshes"][0]["primitives"][0]
    IM = np.asarray(image(d, b).convert("RGB")).astype("f4") / 255
    # between chin and collar the skin of the neck takes up the drop of the jaw over its whole length, not within the 16 mm of the fade
    tone_, chin_, inner_ = tex(IM, cuv), gw[G["chin_region"]], np.zeros(len(cv), bool)
    inner_[np.unique(cf)] = True
    inner_ &= np.abs(cv[:, 0] - chin_[:, 0].mean()) > 0.10
    cloth_ = garment_surface(cv, cf, tone_, inner_ & (cv[:, 1] < chin_[:, 1].min() - 0.02), tone_[dd[:, 0] < 0.003])
    free_ = ~cloth_ & (cv[:, 1] < chin_[:, 1].min() + 0.01) & (np.abs(cv[:, 0] - chin_[:, 0].mean()) < 0.07) & (cKDTree(chin_).query(cv)[0] < 0.10)
    free_[ov] = False
    MB = seam.ease(MB, cf, cv, free_)
    rep["neck_eased_points"] = int(free_.sum())
    mv = (np.linalg.norm(np.einsum("tk,kna->tna", wt[::4], MB), axis=2).max(0) > 5e-5) | (moved > 1e-7)
    tu = m.triangle_uvs[FM].astype("f8")
    lo, hi = tu.reshape(-1, 2).min(0), tu.reshape(-1, 2).max(0)
    tu = (tu - lo) / (hi - lo) * 0.98 + 0.01
    tu[..., 1] = 1 - tu[..., 1]
    R0 = 2048
    fid, bb = raster(tu * R0 - 0.5, np.zeros((len(tu), 3)), R0, R0)
    k = fid >= 0
    q = Fp[fid[k]]
    bw = bb[k][..., None]
    P = (gw[q] * bw).sum(1)
    PN = norm((gn[q] * bw).sum(1))
    sf = cf[(near[cf] < 0.02).all(1)]
    ar = np.linalg.norm(np.cross(cv[sf[:, 1]] - cv[sf[:, 0]], cv[sf[:, 2]] - cv[sf[:, 0]]), axis=1) / 2
    rng = np.random.default_rng(0)
    ns = 700000
    ti = np.searchsorted(np.cumsum(ar), rng.random(ns) * ar.sum())
    ti = np.minimum(ti, len(sf) - 1)
    r1, r2 = np.sqrt(rng.random(ns)), rng.random(ns)
    bs = np.stack((1 - r1, r1 * (1 - r2), r1 * r2), 1)
    efr, _b = raster(
        np.stack(((gw[F][:, :, 0] - c["c"][0]) * float(c["S"]) + 512, 512 - (gw[F][:, :, 1] - c["c"][1]) * float(c["S"])), -1),
        gw[F][:, :, 2],
        1024,
        1024,
    )
    eyepx = np.zeros((1024, 1024), "u1")
    kk = efr >= 0
    eyepx[kk] = G["eyes"][F[efr[kk]]].all(1)
    eyepx = cv2.dilate(eyepx, np.ones((5, 5), "u1"))
    SP = (cv[sf[ti]] * bs[..., None]).sum(1)
    SN = (cN[sf[ti]] * bs[..., None]).sum(1)
    sx = np.clip(np.round((SP[:, 0] - c["c"][0]) * float(c["S"]) + 512).astype(int), 0, 1023)
    sy = np.clip(np.round(512 - (SP[:, 1] - c["c"][1]) * float(c["S"])).astype(int), 0, 1023)
    km = eyepx[sy, sx] == 0
    SP, SN, ti, bs = SP[km], SN[km], ti[km], bs[km]
    D, I = cKDTree(SP).query(P, k=24, workers=8)
    good = np.einsum("nka,na->nk", SN[I], PN) > 0.25
    hs_ = np.einsum("nka,na->nk", SP[I] - P[:, None], PN)
    D2 = np.where(good, D, D + 0.02) + 4 * np.maximum(-hs_ - 0.0007, 0)
    a = np.arange(len(P))
    h = D2.argmin(1)
    tr = sf[ti[I[a, h]]]
    dist = D2[a, h]
    p0, e1, e2 = cv[tr[:, 0]], cv[tr[:, 1]] - cv[tr[:, 0]], cv[tr[:, 2]] - cv[tr[:, 0]]
    r = P - p0
    d11, d12, d22, r1, r2 = [(x * y).sum(1) for x, y in ((e1, e1), (e1, e2), (e2, e2), (r, e1), (r, e2))]
    den = np.maximum(d11 * d22 - d12**2, 1e-20)
    b1, b2 = np.clip((d22 * r1 - d12 * r2) / den, 0, 1), np.clip((d11 * r2 - d12 * r1) / den, 0, 1)
    ss = np.maximum(b1 + b2, 1)
    b1 /= ss
    b2 /= ss
    col = tex(IM, cuv[tr[:, 0]] * (1 - b1 - b2)[:, None] + cuv[tr[:, 1]] * b1[:, None] + cuv[tr[:, 2]] * b2[:, None])
    B = np.zeros((R0, R0, 3), "f4")
    B[k] = col
    pw = np.zeros(len(P))
    fvis = np.zeros(len(P))
    if PH:
        PI0 = {n_: x_.copy() for n_, x_ in PI.items()}
        for n_ in PI:
            im_p = PI[n_]
            gx, gz = pview(n_, gw)
            sel = (patch & G["skin_exterior"])[F].all(1)
            fd, _u = raster(gx[F[sel]], gz[F[sel]], 1024, 1024)
            face_ = fd >= 0
            co_, _h = cv2.findContours(face_.astype("u1"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            full_ = np.zeros((1024, 1024), "u1")
            cv2.drawContours(full_, co_, -1, 1, -1)
            full_ = full_ > 0
            brow_ = np.zeros((1024, 1024), bool)
            bw_ = np.zeros((1024, 1024), bool)
            bw_[face_] = (G["left_brow_region"] | G["right_brow_region"] | G["middle_brow_region"])[F[sel][fd[face_]]].any(1)
            kb_ = G["left_brow_region"] | G["right_brow_region"] | G["middle_brow_region"]
            brow_[face_] = (kb_ | G["left_orbital_region"] | G["right_orbital_region"])[F[sel][fd[face_]]].any(1)
            brow_ &= cv2.dilate((full_ & ~face_).astype("u1"), np.ones((33, 33), "u1")) == 0
            keep_ = np.zeros((1024, 1024), bool)
            kr = np.zeros(nv, bool)
            for a_ in (
                "left_brow_region",
                "right_brow_region",
                "middle_brow_region",
                "left_orbital_region",
                "right_orbital_region",
                "nose_region",
                "upper_lip_region",
                "lower_lip_region",
            ):
                kr |= G[a_]
            keep_[face_] = kr[F[sel][fd[face_]]].any(1)
            keep_ |= full_ & ~face_
            lm_ = im_p @ np.array([0.3, 0.59, 0.11], "f4")
            core = np.zeros((1024, 1024), bool)
            cr = G["nose_region"] | G["left_cheek_region"] | G["right_cheek_region"] | G["forehead_region"]
            core[face_] = cr[F[sel][fd[face_]]].all(1)
            sk_l = np.median(lm_[core])
            dark = (lm_ < 0.62 * sk_l) | (lm_ > 0.96)
            # above the mouth, where no beard can be meant, hair of any colour counts
            row = np.arange(1024)[:, None]
            nose_, brows_ = np.zeros((2, 1024, 1024), bool)
            nose_[face_], brows_[face_] = (g_[F[sel][fd[face_]]].any(1) for g_ in (G["nose_region"], G["left_brow_region"] | G["right_brow_region"]))
            if nose_.any() and brows_.any():
                above = ~full_ & (row < np.nonzero(brows_)[0].min()) & (photo_extend.background(im_p) < 0.02)
                dark = np.where(row < np.nonzero(nose_)[0].max(), portrait_hair.hair_like(im_p, above, core), dark)
            rep["hair_in_portrait_" + n_] = round(float(dark[row[:, 0] < 512].mean()), 3)
            dark = dark.astype("u1")
            nl, lb_, st_, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
            touch = np.unique(lb_[~full_ & (dark > 0)])
            hair = np.isin(lb_, touch[touch > 0]) & (dark > 0) & ~keep_
            dk2 = (lm_ < 0.40 * sk_l).astype("u1")
            lb2 = cv2.connectedComponents(dk2, connectivity=8)[1]
            tc2 = np.unique(lb2[(~full_ | hair) & (dk2 > 0)])
            hair |= np.isin(lb2, tc2[tc2 > 0]) & (dk2 > 0) & brow_
            hair |= (
                (cv2.dilate(hair.astype("u1"), np.ones((41, 41), "u1")) > 0)
                & (lm_ < 0.8 * sk_l)
                & brow_
                & ~cv2.dilate(bw_.astype("u1"), np.ones((9, 9), "u1")).astype(bool)
            )
            keep_ &= ~(brow_ & (cv2.dilate(hair.astype("u1"), np.ones((9, 9), "u1")) > 0))
            hair = (cv2.dilate(hair.astype("u1"), np.ones((13, 13), "u1")) > 0) | (
                (cv2.dilate(hair.astype("u1"), np.ones((45, 45), "u1")) > 0) & (lm_ < 0.88 * sk_l) & ~bw_
            )
            hair &= ~cv2.erode(keep_.astype("u1"), np.ones((9, 9), "u1")).astype(bool)
            good_ = (face_ & ~hair & ~keep_).astype("f4")
            fill = np.zeros_like(im_p)
            wsum = np.zeros((1024, 1024, 1), "f4")
            for sg_ in (9, 24, 60, 150):
                g0 = cv2.GaussianBlur(good_, (0, 0), sg_)[..., None]
                f0 = cv2.GaussianBlur(im_p * good_[..., None], (0, 0), sg_) / np.maximum(g0, 1e-6)
                a_ = np.clip(g0 / 0.12, 0, 1) * (1 - wsum)
                fill += f0 * a_
                wsum += a_
            fill /= np.maximum(wsum, 1e-6)
            h_ = cv2.GaussianBlur(hair.astype("f4"), (0, 0), 4)[..., None]
            TB = tied is not None
            if TB:
                bk = tied[n_].astype("f4") / 255
                bl = bk @ np.array([0.3, 0.59, 0.11], "f4")
                okk = (face_ & ~hair & (bl > 0.62 * np.median(bl[core]))).astype("f4")
                num = cv2.GaussianBlur(im_p * okk[..., None], (0, 0), 30) + 1e-3
                den_ = cv2.GaussianBlur(bk * okk[..., None], (0, 0), 30) + 1e-3
                fill = np.clip(bk * np.clip(num / den_, 0.75, 1.35), 0, 1)
                fb_ = cv2.GaussianBlur((bl > 0.93).astype("f4"), (0, 0), 2)[..., None]
                sm0 = np.median(im_p[core], 0)
                fill = fill * (1 - fb_) + sm0 * fb_
            PI[n_] = im_p * (1 - h_) + fill * h_
            rep["photo_hair_replaced_" + n_] = round(float(hair[face_].mean()), 3)
            Image.fromarray((np.hstack([im_p, PI[n_]]) * 255).clip(0, 255).astype("u1")).save(folder + f"/clean_{n_}.png")
        C_ = np.zeros((len(P), 3))
        C0_ = np.zeros((len(P), 3))
        Wt = np.zeros(len(P))
        ref = None
        for n_ in ("front", "right", "left"):
            xy_, dz = pview(n_, P)
            vz = PN @ pdir(n_)
            gx, gz = pview(n_, gw)
            fr = G["skin"][F].all(1) | G["eyes"][F].all(1)
            fd, fb = raster(gx[F[fr]], gz[F[fr]], 1024, 1024)
            zb = np.full((1024, 1024), -9.0)
            k2 = fd >= 0
            zb[k2] = (gz[F[fr][fd[k2]]] * fb[k2]).sum(1)
            zb = cv2.erode(zb.astype("f4"), np.ones((3, 3)))
            ix_ = np.clip(np.round(xy_).astype(int), 0, 1023)
            seen = dz > zb[ix_[:, 1], ix_[:, 0]] - 0.0015
            cc_ = psamp(n_, xy_)
            c0_ = psamp(n_, xy_, PI0)
            w_ = sm((vz - 0.30) / 0.35) * seen if n_ == "front" else sm((vz - 0.25) / 0.4) * seen * (1 - Wt)
            nob_ = 1 - sm((photo_extend.background(PI0[n_])[ix_[:, 1], ix_[:, 0]] - 0.05) / 0.3)
            w_ = w_ * nob_
            if n_ == "front":
                ref = cc_
                fvis = seen * nob_ * sm((vz - 0.05) / 0.2)
                w_ = np.maximum(w_, between_eyes(P, *(gw[G[e_ + "_eye"] & G["irises"]].mean(0) for e_ in ("left", "right"))) * fvis)
                wf_ = w_
            else:
                o_ = (wf_ > 0.2) & (wf_ < 0.9) & (w_ > 0.05) & portrait_hair.bright_enough(cc_, 1.0)
                gsv = np.clip(np.median(ref[o_] / np.maximum(cc_[o_], 0.02), 0), 0.7, 1.4) if o_.sum() > 200 else np.ones(3)
                rep["side_gain_" + n_] = np.round(gsv, 3).tolist()
                cc_ = cc_ * gsv
                c0_ = c0_ * gsv
            C_ += cc_ * w_[:, None]
            C0_ += c0_ * w_[:, None]
            Wt += w_
        bt = (bdg[q] * bb[k]).sum(1)
        C_ /= np.maximum(Wt, 1e-6)[:, None]
        C0_ /= np.maximum(Wt, 1e-6)[:, None]
        mk_ = (Wt > 0.8) & portrait_hair.bright_enough(C_, 1.2) & portrait_hair.bright_enough(col, 1.2) & (dist < 0.004)
        gl_ = np.clip(np.median(col[mk_] / C_[mk_], 0), 0.8, 1.25)
        rep["photo_to_model_gain"] = np.round(gl_, 3).tolist()
        C_ = np.clip(C_ * gl_, 0, 1)
        C0_ = np.clip(C0_ * gl_, 0, 1)
        dk_ = col.sum(1) < 0.62 * np.median(C_[mk_].sum(1))
        # a collar is no stain on the skin: the photo stays off the garment
        chin_ = gw[G["chin_region"]]
        used_c = np.unique(cf)
        worn_ = np.zeros(len(cv))
        worn_[used_c] = 1
        shoulders_ = (worn_ > 0) & (cv[:, 1] < chin_[:, 1].min() - 0.02) & (np.abs(cv[:, 0] - chin_[:, 0].mean()) > 0.10)
        garment_ = garment_surface(cv, cf, tex(IM, cuv), shoulders_, C_[mk_])
        worn_ = (garment_[tr] * np.stack((1 - b1 - b2, b1, b2), 1)).sum(1)
        rep["garment_texels"] = round(float((worn_ > 0.5).mean()), 4)
        ch_ = lambda x_: x_ / np.maximum(x_.sum(1, keepdims=True), 0.05)
        mix_ = np.linalg.norm(ch_(C_) - ch_(col), axis=1) > 0.07
        rep["hair_on_skin_share_left_out"] = round(
            float(
                (mix_ & (~dk_) & (Wt > 0.35) & (np.abs(bt) < 0.035) & (dist < 0.003)).sum()
                / max(((~dk_) & (Wt > 0.35) & (np.abs(bt) < 0.035) & (dist < 0.003)).sum(), 1)
            ),
            3,
        )  # hair in one picture over skin in the other says nothing about the tone
        okr = ((~dk_) & (~mix_) & (Wt > 0.35) & (np.abs(bt) < 0.035) & (dist < 0.003)).astype("f4")
        nr_ = np.zeros((R0, R0, 3), "f4")
        wr_ = np.zeros((R0, R0), "f4")
        nr_[k] = (np.log((col + 0.03) / (C_ + 0.03)) * okr[:, None]).astype("f4")
        wr_[k] = okr
        lr = np.zeros((R0, R0, 3), "f4")
        lw = np.zeros((R0, R0, 1), "f4")
        for sg_ in (160, 400):
            g1 = cv2.GaussianBlur(wr_, (0, 0), sg_)[..., None]
            a1 = np.clip(g1 / 0.15, 0, 1) * (1 - lw)
            lr += cv2.GaussianBlur(nr_, (0, 0), sg_) / np.maximum(g1, 1e-6) * a1
            lw += a1
        av_ = np.zeros((R0, R0, 3), "f4")
        av_[k] = C_
        ak_ = np.zeros((R0, R0), "f4")
        ak_[k] = 1
        av_ = (cv2.GaussianBlur(av_, (0, 0), R0 / 160) / np.maximum(cv2.GaussianBlur(ak_, (0, 0), R0 / 160), 1e-3)[..., None])[k]
        tn_ = photo_extend.tone(np.exp(np.clip(lr[k], -0.35, 0.35) * (1 - sm((bt - 0.004) / 0.032))[:, None]), av_, np.median(C_[mk_], 0))
        del av_, ak_
        C0_ = np.clip(C0_ * tn_, 0, 1)
        C_ = np.clip(C_ * tn_, 0, 1)
        nb_ = sm((0.032 - bt) / 0.014)[:, None]
        C_ = C_ * (1 - nb_) + C0_ * nb_
        pw = sm(Wt / 0.35) * sm((bt - 0.003) / 0.014)
        # the photo goes on over the border onto the generated surface; the face then uses it up to its own edge
        eb_ = np.flatnonzero((np.abs(bt) < 0.002) & (np.arange(len(bt)) % 3 == 0))
        ears_ = np.zeros(nv, bool)
        [np.logical_or(ears_, G[k_], out=ears_) for k_ in G if k_ == "ears"]
        ext_ = (G["skin_exterior"].astype(float)[q] * bb[k]).sum(1) * (1 - worn_)
        clear_ = (Wt > 0.6) & (ext_ > 0.5)
        IM2, Qe, ee, shown_, re_ = photo_extend.extend(
            IM,
            cv2_,
            cN2,
            cuv,
            cf[ki],
            bd,
            gw,
            Fp,
            gw[ears_],
            pview,
            pdir,
            psamp,
            PI0,
            {n_: rep.get("side_gain_" + n_) or [1, 1, 1] for n_ in PI},
            gl_,
            np.median(C_[mk_], 0),
            P[eb_],
            np.clip(lr[k][eb_], -0.35, 0.35),
            accessor(d, b, prim["attributes"]["TEXCOORD_0"])[accessor(d, b, prim["indices"]).reshape(-1, 3).astype(int)],
            float(gw[G["chin_region"]][:, 1].min()),
            garment_,
            (P[clear_], C_[clear_]),
            (gw[G["skin_exterior"]], gn[G["skin_exterior"]], float(gw[G["eyes"]][:, 1].mean())),
        )
        rep.update(re_)
        Image.fromarray((np.clip(IM2, 0, 1) * 255 + 0.5).astype("u1")).save(folder + "/base_albedo.png")
        nr2 = np.flatnonzero(bt < 0.030)
        de_, je_ = cKDTree(Qe).query(P[nr2], k=12, workers=8)
        se_ = np.zeros(len(P))
        se_[nr2] = np.median(ee[je_], 1) * (de_[:, 0] < 0.030)
        pw = np.maximum(pw, sm(Wt / 0.35) * se_)
        hd_ = np.zeros((R0, R0), "u1")
        hd_[k] = dk_
        hd_ = cv2.dilate(cv2.morphologyEx(hd_, cv2.MORPH_OPEN, np.ones((9, 9), "u1")), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (71, 71)))
        an_ = np.zeros((R0, R0), "u1")
        an_[k] = ((col.sum(1) < 0.93 * C_.sum(1)) | (dist > 0.0025)) & (Wt > 0.5) & (hd_[k] == 0) & (bt > -0.006)
        rep["stain_texels"] = round(float(an_[k].mean()), 4)
        an_ = cv2.GaussianBlur(
            cv2.dilate(cv2.morphologyEx(an_, cv2.MORPH_OPEN, np.ones((3, 3), "u1")), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))).astype(
                "f4"
            ),
            (0, 0),
            6,
        )
        pw = np.maximum(pw, np.clip(an_[k] * 1.6, 0, 1) * sm(Wt / 0.35)) * (1 - worn_)
        rep["border_tone_shift_p95"] = round(float(np.percentile(np.abs(lr[k][np.abs(bt) < 0.006]), 95)), 3)
        # the face fades into what the body really shows (IM2); outer skin that no portrait shows takes the photographed colour around it, on the face as on the body
        gen_ = tex(IM2, cuv[tr[:, 0]] * (1 - b1 - b2)[:, None] + cuv[tr[:, 1]] * b1[:, None] + cuv[tr[:, 2]] * b2[:, None])
        col = gen_ * (1 - pw)[:, None] + C_ * pw[:, None]
        col = photo_extend.carry(P, col, pw * (ext_ > 0.5), (1 - sm(pw / 0.6)) * ext_, shown_)
        B[k] = col
        rep["photo_texel_share"] = round(float((pw > 0.5)[(G["skin_exterior"][q]).all(1)].mean()), 3)
        kv = np.unique(cf[ki])
        kc = tex(IM, cuv[kv])
        dkv = kc.sum(1) < 0.55 * np.median(C_[mk_].sum(1))
        HT = cKDTree(cv2_[kv[dkv]])
        st = np.arange(0, len(P), 7)
        cvd = np.zeros(len(st), bool)
        for h_ in (0.003, 0.007, 0.012, 0.018):
            cvd |= HT.query(P[st] + PN[st] * h_, workers=8)[0] < max(0.0025, 0.45 * h_)
        ky, kx = np.nonzero(k)
        cm = np.zeros((512, 512), "f4")
        cn_ = np.zeros((512, 512), "f4")
        np.add.at(cm, (ky[st] // 4, kx[st] // 4), cvd)
        np.add.at(cn_, (ky[st] // 4, kx[st] // 4), 1)
        cm = (cm > 0.5 * np.maximum(cn_, 1)).astype("u1")
        cl_ = cv2.morphologyEx(
            cv2.copyMakeBorder(cm, 80, 80, 80, 80, cv2.BORDER_CONSTANT), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (61, 61))
        )[80:-80, 80:-80]
        hc = np.median(kc[dkv], 0)
        hm_ = cv2.GaussianBlur(cv2.resize(cv2.erode(cl_, np.ones((5, 5), "u1")).astype("f4"), (R0, R0)), (0, 0), 16)[k][:, None] * (
            pw[:, None] > 0.02
        )
        Image.fromarray(np.hstack([cm, cl_]) * 255).save(folder + "/hair_cover.png")
        hw_ = sm(Wt / 0.35)[:, None]
        col = col * (1 - hm_) + (C0_ * hw_ + hc * (1 - hw_)) * hm_
        B[k] = col
        rep["hair_covered_texels"] = round(float((hm_ > 0.5).mean()), 3)
    vis = G["skin_exterior"].astype(float)
    ext = (vis[q] * bb[k]).sum(1)
    bad = np.zeros((R0, R0), "u1")
    bad[k] = ((dist > 0.0012) & (pw < 0.5)) | ((ext < 0.5) & (fvis < 0.5))
    bad = cv2.dilate(bad, np.ones((3, 3), "u1"))
    bad[~k] = 1
    dl = cKDTree(gw[(G["upper_lip"] | G["lower_lip"]) & G["skin_exterior"]]).query(gw)[0]
    deep = np.zeros((R0, R0))
    deep[k] = (np.where(G["mouth_sock"], sm((dl - 0.002) / 0.006), 0)[q] * bb[k]).sum(1)
    inward = np.zeros((R0, R0))
    inward[k] = (dl[q] * bb[k]).sum(1) / s
    u8 = (np.clip(B, 0, 1) * 255).astype("u1")
    small = (
        cv2.resize(
            cv2.inpaint(
                cv2.resize(u8, (1024, 1024), interpolation=cv2.INTER_AREA),
                cv2.resize(bad, (1024, 1024), interpolation=cv2.INTER_NEAREST),
                6,
                cv2.INPAINT_TELEA,
            ),
            (R0, R0),
            interpolation=cv2.INTER_CUBIC,
        ).astype("f4")
        / 255
    )
    # eyelid skin: painted lashes are not usable once the lid closes, so refill the lid from around it and draw a lash line on the rim
    rimv = np.flatnonzero(np.asarray(A @ G["eye_sockets"].astype(float)).ravel() * G["skin_exterior"] > 0)
    rimv = rimv[cKDTree(gw[G["eye_interiors"]]).query(gw[rimv])[0] < 0.006]
    dr_, ir_ = cKDTree(gw[rimv]).query(gw)
    bm = np.linalg.norm(BL, axis=1)
    up = bm[rimv] > 0.004
    lz = np.where(G["skin_exterior"], np.maximum(sm((0.0032 - dr_) / 0.0012), sm((bm - 0.0015) / 0.0015)), 1) * (
        cKDTree(gw[G["eye_interiors"]]).query(gw)[0] < 0.02
    )
    lzt = np.zeros((R0, R0), "f4")
    lzt[k] = (lz[q] * bb[k]).sum(1)
    vmap = np.zeros((R0, R0), "f4")
    vmap[k] = fvis * (pw > 0.5)
    vmap = cv2.GaussianBlur(vmap, (0, 0), 2.0)
    hole = ((lzt > 0.02) | (bad > 0)).astype("u1")
    s1 = cv2.resize(u8, (512, 512), interpolation=cv2.INTER_AREA)
    h1 = (cv2.resize(hole * 255, (512, 512), interpolation=cv2.INTER_AREA) > 0).astype("u1")
    lidc = cv2.GaussianBlur(cv2.inpaint(s1, h1, 8, cv2.INPAINT_NS), (0, 0), 4)
    lidc = cv2.resize(lidc, (R0, R0), interpolation=cv2.INTER_CUBIC).astype("f4") / 255
    drt, iup = cKDTree(gw[rimv]).query(P, workers=8)
    upp = up[iup]
    lash = np.zeros((R0, R0), "f4")
    lash[k] = np.where(upp, 0.80 * np.exp(-((drt / 0.0009) ** 2)), 0.35 * np.exp(-((drt / 0.0006) ** 2)))
    mix = cv2.GaussianBlur(bad.astype("f4"), (0, 0), 1.5)[..., None]
    mix = np.maximum(mix, bad[..., None])
    B = B * (1 - mix) + small * mix
    lzt = lzt * (1 - vmap)
    lash = lash * (1 - vmap)
    B = B * (1 - lzt[..., None]) + lidc * lzt[..., None]
    B = B * (1 - lash[..., None]) + np.array([0.05, 0.035, 0.03]) * lash[..., None]
    B = B * (1 - deep[..., None]) + wall_colour(inward) * deep[..., None]
    # the closed-mouth shadow of the photo is painted on the inner lip edge and would stretch into a black line in a smile: take the lip colour from further out
    lipv = (G["upper_lip"] | G["lower_lip"]) & G["skin_exterior"]
    sockv = np.flatnonzero(G["mouth_sock"] & (np.asarray(A @ lipv.astype(float)).ravel() > 0))
    le = cKDTree(gw[sockv]).query(P, workers=8)[0]
    lx = (lipv[q] * bb[k]).sum(1) > 0.5
    DL = 0.0024
    for uplo in (G["upper_lip"], G["lower_lip"]):
        on = lx & ((uplo[q] * bb[k]).sum(1) > 0.5)
        src_ = np.flatnonzero(on & (le > DL) & (le < DL + 0.0012))
        dst = np.flatnonzero(on & (le < DL + 0.0006))
        if len(src_) > 50 and len(dst):
            Bk = B[k]
            dq, iq = cKDTree(P[src_]).query(P[dst], k=min(40, len(src_)), workers=8)
            nc = np.median(Bk[src_][iq], 1)
            wl_ = (1 - sm((le[dst] - DL * 0.6) / (DL * 0.4 + 0.0006)))[:, None]
            lum = lambda x_: x_.sum(1, keepdims=True)
            dk3 = sm((lum(nc) * 0.97 - lum(Bk[dst])) / (0.12 * lum(nc)))
            Bk[dst] = Bk[dst] * (1 - wl_ * dk3) + nc * wl_ * dk3
            B[k] = Bk
    # same for the dark spots of the closed mouth corners: fade them to the surrounding colour, keep a light crease. In a beard they are the gaps between its hairs and stay
    xo = (G["skin_exterior"][q] * bb[k]).sum(1) > 0.5
    lv = np.flatnonzero(lipv)
    rep["corner_spot_texels"] = []
    corners_ = gw[lv[gw[lv, 0].argmin()]], gw[lv[gw[lv, 0].argmax()]]
    y_, x_ = np.nonzero(k)
    next_ = (np.diff(x_) == 1) & (np.diff(y_) == 0)
    away_ = np.full(k.shape, np.inf)
    away_[k] = np.where(xo & ((lipv[q] * bb[k]).sum(1) < 0.2), np.min([np.linalg.norm(P - c, axis=1) for c in corners_], 0) / s, np.inf)
    rep["beard_at_the_mouth"] = lip_colour.grows_beard(
        (B @ np.array([0.2126, 0.7152, 0.0722])).astype("f4"), k, (away_ > 0.003) & (away_ < 0.012), float(np.median(np.linalg.norm(np.diff(P, axis=0)[next_], axis=1))) * 1000 / s
    )[0]
    for cv_ in () if rep["beard_at_the_mouth"] else corners_:
        ne = np.flatnonzero(xo & (np.linalg.norm(P - cv_, axis=1) < 0.012))
        Bk = B[k]
        L_ = Bk[ne].sum(1)
        ref_ = np.median(L_[np.linalg.norm(P[ne] - cv_, axis=1) > 0.005])
        rt_ = L_ / ref_
        cl = ne[rt_ > 0.80]
        dk4 = ne[rt_ < 0.86]
        rep["corner_spot_texels"].append(int((rt_ < 0.6).sum()))
        if len(cl) > 100 and len(dk4):
            fl_ = np.median(Bk[cl][cKDTree(P[cl]).query(P[dk4], k=60, workers=8)[1]], 1) * 0.66
            a_ = (1 - sm((Bk[dk4].sum(1) / ref_ - 0.42) / 0.22)) * sm((0.012 - np.linalg.norm(P[dk4] - cv_, axis=1)) / 0.003)
            Bk[dk4] = Bk[dk4] * (1 - a_[:, None]) + fl_ * a_[:, None]
            B[k] = Bk
    # carry the colours over the UV borders, so that no bright seam shows inside the mouth
    bw = k.astype("f4")
    for _ in range(4):
        g_ = cv2.GaussianBlur(bw, (0, 0), 2)
        nb2 = (bw == 0) & (g_ > 0.02)
        bl_ = cv2.GaussianBlur((B * bw[..., None]).astype("f4"), (0, 0), 2)
        B[nb2] = bl_[nb2] / g_[nb2][:, None]
        bw[nb2] = 1
    skin_png = Image.fromarray((np.clip(B, 0, 1) * 255).astype("u1"))
    skin_png.save(folder + "/face_albedo.png")
    Image.fromarray(bad * 255).save(folder + "/face_filled.png")
    rep["texels_filled_visible_skin"] = round(float(((dist > 0.0012) & (ext > 0.5)).mean()), 4)
    # ---- iris colour from the character's own painted eye
    im0 = np.asarray(Image.open(folder + "/char_tex.png")).astype("f4") / 255
    ic = []
    for eye in ("left_eye", "right_eye"):
        ip = gw[G[eye] & G["irises"]]
        ct_ = ip.mean(0)
        rad = np.linalg.norm(ip - ct_, axis=1).max()
        px = np.array([ct_[0] - c["c"][0], c["c"][1] - ct_[1]]) * float(c["S"]) + 512
        yy, xx = np.mgrid[0:1024, 0:1024]
        rr = np.hypot(xx - px[0], yy - px[1]) / (rad * float(c["S"]))
        pc = im0[(rr > 0.4) & (rr < 0.9)]
        ic.append(np.median(pc[pc.sum(1) < np.percentile(pc.sum(1), 60)], 0))
    if PH:
        ic = []
        for eye in ("left_eye", "right_eye"):
            xi = pview("front", gw[G[eye] & G["irises"]])[0]
            ce = xi.mean(0)
            ra = np.linalg.norm(xi - ce, axis=1).max()
            yy, xx = np.mgrid[0:1024, 0:1024]
            rr = np.hypot(xx - ce[0], yy - ce[1]) / ra
            pc = PI["front"][(rr > 0.5) & (rr < 0.85) & (yy > ce[1] - 0.3 * ra)]
            ic.append(np.median(pc[pc.sum(1) < np.percentile(pc.sum(1), 70)], 0))
    iris_rgb = np.clip(np.mean(ic, 0), 0.03, 0.6)
    rep["iris_rgb"] = iris_rgb.round(3).tolist()
    np.savez(
        folder + "/face.npz",
        TF=TF,
        TU=TU,
        gw=gw,
        F=F,
        patch=patch,
        MT=MT,
        wt=wt,
        MB=MB.astype("f4"),
        ki=ki,
        cv2=cv2_.astype("f4"),
        cN2=cN2.astype("f4"),
        Fp=Fp,
        tu=tu,
        gn=gn,
        mv=mv,
        ex=ex,
        iris=iris_rgb,
        iris_r=np.mean(iris_r),
        bdg=bdg,
        s=s,
        R=R,
        t=t,
    )
    json.dump(rep, open(folder + "/face_report.json", "w"), indent=1)
    return rep
