"""Expression wrinkles of the forehead and the skin between the brows, and the fold of the cheek from the nose past the corner of the mouth.

The skin there is refined to about 0.5 mm (same surface, same UVs) and gets one morph target per fold line. Line positions are fixed on the GNM template, so
they follow every character's own brows. Depth comes from how much the expression shortens the skin across the line: a fold of wavelength L that takes up the
shortening e has amplitude L/pi*sqrt(e); FOLD is the share the fold takes."""

import json
import shutil

import numpy as np
from PIL import Image
import scipy.sparse as sp
from scipy.ndimage import gaussian_filter1d
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

from . import say
from . import gnm
from .export_face import timing
from .glb_edit import Writer, accessor, load

EASE, FOLD, SHADE, WIDTH, SHARP, LEVELS = 1.0, 0.7, 0.4, 0.45, 0.7, 3


def wobble(k, x, a):
    """a line of the skin is never quite straight: a small wave, the same in every run. k: which line"""
    r = np.random.default_rng(1000 + k)
    return a * sum(r.normal() * np.sin(x * w + r.uniform(0, 6.3)) for w in (0.07, 0.13, 0.21, 0.34)) / 2


def cheek_x(y, side):
    """mm to the side of the fold of the cheek at the height y (template mm from the point between the irises), and its small wave.
    The head model pushes the skin together along this line when a mouth opens wide or the cheek rises, but its mesh is too coarse for the crease"""
    return np.interp(-np.asarray(y, float), (38, 43, 49, 55, 61, 67, 80), (21.2, 22.2, 24.2, 26.6, 28.8, 30.4, 33.6)) + wobble(200 + side, y, 0.25)


def cheek_fold(side):
    """(name, points (n, 2), wavelength, direction across it, strength (n)) of the fold on one side, 1: left, -1: right"""
    sm = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))
    y = np.linspace(-41, -77, 60)
    u = (y[0] - y) / (y[0] - y[-1])
    across = np.array([35.0 * side, 12.0, 0]) / np.hypot(35, 12)
    strength = sm(u / 0.3) * sm((1 - u) / 0.45) * np.clip(1 + 0.2 * wobble(210 + side, y, 1.0), 0.8, 1.15) * (1.0 if side > 0 else 0.92)
    return f'cheek_{"L" if side > 0 else "R"}', np.c_[cheek_x(y, side) * side, y], 11.0, across, strength


def add_wrinkles(src, folder, models, out, start, frames_in_clip=None, fps=24.0, colour=False):
    sm = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))
    rep = {}
    z = np.load(folder + "/face.npz")
    G = np.load(folder + "/groups.npz")
    gw, F, MT, wt, Fp, tu, gn, bdg = [z[k] for k in ("gw", "F", "MT", "wt", "Fp", "tu", "gn", "bdg")]
    m = gnm.shape(models)
    T = m() * 1000
    ic = [T[G[k] & G["irises"]].mean(0) for k in ("left_eye", "right_eye")]
    T = T - (ic[0] + ic[1]) / 2
    scale = (
        np.median(np.linalg.norm(gw[Fp[:, 0]] - gw[Fp[:, 1]], axis=1) / np.maximum(np.linalg.norm(T[Fp[:, 0]] - T[Fp[:, 1]], axis=1), 1e-6)) * 1000
    )  # character mm per template mm

    # ---- fold lines on the template, mm from the point between the irises: x to the side, y up. (name, points, wavelength, direction of the shortening, share)
    wob = wobble
    lines = []
    S_of = []  # S_of: signed distance to the line, used to put mesh vertices exactly on it
    FY = [
        lambda x, i=i, u0=u0: u0 + 2.6 * np.exp(-(((np.abs(x) - 21) / 12) ** 2)) - 0.0016 * x**2 + wob(10 * i, x, 0.8)
        for i, u0 in enumerate((33.5, 41.0, 48.5))
    ]
    GX = [
        lambda y, q=q, y1=y1: 5.0
        + 3.2 * np.clip((y - 9.5) / (y1 - 9.5), 0, 1) ** 1.8
        + 0.7 * np.sin(np.clip((y - 9.5) / (y1 - 9.5), 0, 1) * np.pi)
        + wob(50 + q, y, 0.5)
        for q, y1 in ((1, 29.0), (-1, 27.0))
    ]
    for q, side in enumerate((1, -1)):
        for i, (ext, shr) in enumerate(((34, 0.75), (40, 1.0), (36, 0.8))):
            x = np.linspace(-3, ext, 60)
            e = sm((x + 3) / 6) * sm((ext - x) / 14) * np.clip(1 + 0.4 * wob(100 + 10 * i + side, x, 1.0), 0.35, 1.25)
            lines.append(
                (
                    f'forehead_{i+1}_{"L" if side>0 else "R"}',
                    np.c_[x * side, FY[i](x * side)],
                    8.0,
                    np.array([0, 1.0, 0]),
                    np.clip(e, 0, 1.3) * shr,
                    None,
                )
            )
            if q == 0:
                S_of.append((lambda P, i=i, ext=ext: (P[:, 1] - FY[i](P[:, 0]), np.abs(P[:, 0]) < ext)))
        y = np.linspace(9.5, 29 if side > 0 else 27, 40)
        s = (y - y[0]) / (y[-1] - y[0])
        lines.append(
            (
                f'glabella_{"L" if side>0 else "R"}',
                np.c_[GX[q](y) * side, y],
                8.0,
                np.array([1.0, 0, 0]),
                sm(s / 0.35) * sm((1 - s) / 0.45) * (1.0 if side > 0 else 0.85) * np.clip(1 + 0.3 * wob(150 + side, y, 1.0), 0.5, 1.2),
                None,
            )
        )
        S_of.append(lambda P, q=q, side=side, y1=y[-1]: (P[:, 0] * side - GX[q](P[:, 1]), (P[:, 1] > 9.5) & (P[:, 1] < y1)))
        lines.append((*cheek_fold(side), None))
        S_of.append(lambda P, side=side: (P[:, 0] * side - cheek_x(P[:, 1], side), (P[:, 1] < -41) & (P[:, 1] > -77)))
    NY = lambda x: 5.5 - 0.028 * x**2 + wob(77, x, 0.25)
    S_of.append(lambda P: (P[:, 1] - NY(P[:, 0]), np.abs(P[:, 0]) < 9))
    x = np.linspace(-9, 9, 40)
    lines.append(("nose_root", np.c_[x, NY(x)], 7.0, np.array([0, 1.0, 0]), sm((x + 9) / 6) * sm((9 - x) / 6) * 0.5, None))
    # short, shallow side lines between the long ones; they open together with the long line they belong to
    for q, side in enumerate((1, -1)):
        rg = np.random.default_rng(300 + q)
        for i, (a_, b_, mix) in enumerate(((0, 1, 0.5), (1, 2, 0.45), (1, 2, 0.6), (0, 1, 0.62))):
            x0 = [4, 13, 24, 20][i] + rg.uniform(-3, 3)
            x1 = x0 + rg.uniform(10, 16)
            fy = (
                lambda x, a_=a_, b_=b_, mix=mix, k=400 + 10 * q + i, side=side: FY[a_](x * side) * (1 - mix) + FY[b_](x * side) * mix + wob(k, x, 0.7)
            )
            x = np.linspace(x0, x1, 30)
            u = (x - x0) / (x1 - x0)
            lines.append(
                (
                    f"side_{i}_{q}",
                    np.c_[x * side, fy(x)],
                    4.5,
                    np.array([0, 1.0, 0]),
                    0.7 * sm(u / 0.4) * sm((1 - u) / 0.4),
                    f'forehead_{2 if i in (1,2) else 1}_{"L" if side>0 else "R"}',
                )
            )
            S_of.append(lambda P, fy=fy, side=side, x0=x0, x1=x1: (P[:, 1] - fy(P[:, 0] * side), (P[:, 0] * side > x0) & (P[:, 0] * side < x1)))
        y = np.linspace(13, 22.5 - 1.5 * q, 30)
        u = (y - y[0]) / (y[-1] - y[0])
        gx = lambda y, k=450 + q: 10.6 + 0.16 * (y - 13) + wob(k, y, 0.3)
        lines.append(
            (
                f"side_g_{q}",
                np.c_[gx(y) * side, y],
                4.5,
                np.array([1.0, 0, 0]),
                0.7 * sm(u / 0.4) * sm((1 - u) / 0.5),
                f'glabella_{"L" if side>0 else "R"}',
            )
        )
        S_of.append(lambda P, gx=gx, side=side, y1=y[-1]: (P[:, 0] * side - gx(P[:, 1]), (P[:, 1] > 13) & (P[:, 1] < y1)))
    # ---- lift the lines to the template surface and measure every vertex's distance to them along the surface normal plane
    sk = np.flatnonzero(G["skin_exterior"] & (T[:, 2] > -60))
    tf = Fp[np.isin(Fp, sk).all(1)]
    cen = T[tf]
    b0 = np.r_[cen.mean(1), T[sk]]
    tr = cKDTree(b0[:, :2])
    L3 = []
    for nm, p, lam, ax, en, own in lines:
        d, i = tr.query(p, k=6)
        w = 1 / np.maximum(d, 0.3) ** 2
        L3.append(np.c_[p, (b0[i][..., 2] * w).sum(1) / w.sum(1)])
    near = np.full(len(T), 1e9)
    allp = np.concatenate(L3)
    near = cKDTree(allp).query(T)[0]
    # ---- refine: whole triangles near a line are divided evenly (LEVELS times in four); neighbours are split to match, so no gaps can open
    Fa, Ua = Fp.copy(), tu.astype("f8").copy()
    par = []
    Tt = T.copy()
    n0 = len(T)
    Xl = gw.copy()
    REG = 9.0
    inside = bdg[Fp].min(1) > 0.002
    # 2: the skin at a narrow fold, 1: only at the wide fold of a cheek, for which half as fine a mesh is enough (it is large: at full fineness the file grows by 40 %)
    narrow = cKDTree(np.concatenate([q for q, l in zip(L3, lines) if not l[0].startswith("cheek")])).query(T)[0]
    inz = np.where(inside & (narrow[Fp].min(1) < REG - 3), 2, np.where(inside & (near[Fp].min(1) < REG - 3), 1, 0))
    for it in range(LEVELS):
        E = np.sort(np.stack([Fa[:, [0, 1]], Fa[:, [1, 2]], Fa[:, [2, 0]]], 1).reshape(-1, 2), 1)
        ue, inv = np.unique(E, axis=0, return_inverse=True)
        inv = inv.reshape(-1, 3)
        mk = np.zeros(len(ue), bool)
        mk[inv[inz > (it == LEVELS - 1)]] = True
        vid = np.full(len(ue), -1)
        vid[mk] = len(Tt) + np.arange(mk.sum())
        par.append(ue[mk])
        Tt = np.r_[Tt, (Tt[ue[mk, 0]] + Tt[ue[mk, 1]]) / 2]
        Xl = np.r_[Xl, (Xl[ue[mk, 0]] + Xl[ue[mk, 1]]) / 2]
        M = vid[inv]
        k = (M >= 0).sum(1)
        nf, nu, nz = [Fa[k == 0]], [Ua[k == 0]], [inz[k == 0]]
        um = (Ua + np.roll(Ua, -1, 1)) / 2
        q = k == 3
        a, u, h, v = Fa[q], Ua[q], M[q], um[q]
        nf += [np.c_[a[:, 0], h[:, 0], h[:, 2]], np.c_[h[:, 0], a[:, 1], h[:, 1]], np.c_[h[:, 2], h[:, 1], a[:, 2]], h]
        nu += [np.stack((u[:, 0], v[:, 0], v[:, 2]), 1), np.stack((v[:, 0], u[:, 1], v[:, 1]), 1), np.stack((v[:, 2], v[:, 1], u[:, 2]), 1), v]
        nz += [inz[q]] * 4
        for r in range(3):
            o = [r, (r + 1) % 3, (r + 2) % 3]
            q = (k == 1) & (M[:, r] >= 0)
            a, u, h, v = Fa[q][:, o], Ua[q][:, o], M[q][:, r], um[q][:, r]
            nf += [np.c_[a[:, 0], h, a[:, 2]], np.c_[h, a[:, 1], a[:, 2]]]
            nu += [np.stack((u[:, 0], v, u[:, 2]), 1), np.stack((v, u[:, 1], u[:, 2]), 1)]
            nz += [inz[q]] * 2
            q = (k == 2) & (M[:, r] < 0)
            a, u = Fa[q][:, o], Ua[q][:, o]
            h1, h2 = M[q][:, o[1]], M[q][:, o[2]]
            v1, v2 = um[q][:, o[1]], um[q][:, o[2]]  # edge 0-1 stays whole
            nf += [np.c_[h2, h1, a[:, 2]], np.c_[a[:, 0], a[:, 1], h1], np.c_[a[:, 0], h1, h2]]
            nu += [np.stack((v2, v1, u[:, 2]), 1), np.stack((u[:, 0], u[:, 1], v1), 1), np.stack((u[:, 0], v1, v2), 1)]
            nz += [inz[q]] * 3
        Fa, Ua, inz = np.concatenate(nf), np.concatenate(nu), np.concatenate(nz)
    inz = inz > 0

    def lin(f):
        f = [np.asarray(f, "f8")]
        cur = f[0]
        for e in par:
            cur = np.r_[cur, (cur[e[:, 0]] + cur[e[:, 1]]) / 2]
        return slide(cur)

    # ---- put vertices exactly on the lines: of every edge a line crosses, the nearer end slides along that edge onto the line (at most half an edge)
    snap = {}
    Eu = np.unique(np.sort(np.stack([Fa[inz][:, [0, 1]], Fa[inz][:, [1, 2]], Fa[inz][:, [2, 0]]], 1).reshape(-1, 2), 1), axis=0)
    cu = np.zeros((len(Tt), 2))
    cu[Fa.reshape(-1)] = Ua.reshape(-1, 2)
    seam = np.zeros(len(Tt), bool)
    np.logical_or.at(seam, Fa.reshape(-1), np.abs(cu[Fa.reshape(-1)] - Ua.reshape(-1, 2)).max(1) > 1e-7)
    for sf in S_of:
        s_, ok = sf(Tt)
        a, b_ = Eu.T
        q = ok[a] & ok[b_] & (s_[a] * s_[b_] < 0) & ~seam[a] & ~seam[b_] & (np.abs(s_[a]) < 1.5) & (np.abs(s_[b_]) < 1.5)
        a, b_ = a[q], b_[q]
        sw = np.abs(s_[a]) > np.abs(s_[b_])
        a, b_ = np.where(sw, b_, a), np.where(sw, a, b_)
        al = s_[a] / (s_[a] - s_[b_])
        for v_, n__, x_ in sorted(zip(a, b_, al), key=lambda k: -k[2]):
            snap[int(v_)] = (int(n__), float(x_))  # the shortest slide wins
    sv = np.array(sorted(snap))
    sn = np.array([snap[k][0] for k in sv])
    sa = np.array([snap[k][1] for k in sv])

    def slide(y):
        y = y.copy()
        a = sa.reshape(-1, *[1] * (y.ndim - 1))
        y[sv] = y[sv] * (1 - a) + y[sn] * a
        return y

    cu = slide(cu)
    q = np.isin(Fa, sv)
    Ua[q] = cu[Fa[q]]
    Tt = slide(Tt)
    rep["vertices_on_lines"] = len(sv)
    N = len(Tt)
    rep.update(skin_faces=[len(Fp), len(Fa)], skin_vertices=[int(len(np.unique(Fp))), int(len(np.unique(Fa)))], passes=len(par))
    # ---- smooth in-between points (thin plate through the original vertices): linear in the vertices, so the same matrix serves the rest shape and every morph target
    P = slide(Xl) * 1000
    dT = cKDTree(allp).query(Tt)[0]
    Fall, Fa = Fa, Fa[inz]
    cot = np.zeros((len(Fa), 3))
    for r in range(3):
        a, b, c_ = P[Fa[:, r]], P[Fa[:, (r + 1) % 3]], P[Fa[:, (r + 2) % 3]]
        u, v = b - a, c_ - a
        cot[:, r] = np.clip((u * v).sum(1) / np.maximum(np.linalg.norm(np.cross(u, v), axis=1), 1e-9), -3, 3)
    I = np.r_[Fa[:, 1], Fa[:, 2], Fa[:, 0]]
    J = np.r_[Fa[:, 2], Fa[:, 0], Fa[:, 1]]
    w = cot.T.reshape(-1) / 2
    Wm = sp.coo_matrix((np.r_[w, w], (np.r_[I, J], np.r_[J, I])), (N, N)).tocsr()
    La = sp.diags(np.asarray(Wm.sum(1)).ravel()) - Wm
    ar = np.linalg.norm(np.cross(P[Fa[:, 1]] - P[Fa[:, 0]], P[Fa[:, 2]] - P[Fa[:, 0]]), axis=1) / 6
    ma = np.zeros(N)
    for r in range(3):
        np.add.at(ma, Fa[:, r], ar)
    usedv = np.zeros(N, bool)
    usedv[Fall] = True
    inr = np.zeros(N, bool)
    inr[Fa] = True
    Ein = np.sort(np.stack([Fa[:, [0, 1]], Fa[:, [1, 2]], Fa[:, [2, 0]]], 1).reshape(-1, 2), 1)
    ue, cn = np.unique(Ein, axis=0, return_counts=True)
    rim = np.zeros(N, bool)
    rim[ue[cn == 1]] = True
    free = inr & (np.arange(N) >= n0) & ~rim
    fi = np.flatnonzero(free)
    act = inr & ~rim
    ai = np.flatnonzero(act)
    Q = La[ai].T @ sp.diags(1 / np.maximum(ma[ai], 1e-3)) @ La[ai]
    lu = splu(Q[fi][:, fi].tocsc())
    Qr = Q[fi][:, np.flatnonzero(~free)].tocsr()

    def smooth(f):  # the smooth surface is evaluated at the slid points by sliding in the original parametrisation
        y = lin(f)
        s = y.shape
        y = y.reshape(N, -1)
        y[fi] = lu.solve(-(Qr @ y[~free]))
        return y.reshape(s)

    off = gn * (0.0008 * sm((0.003 - bdg) / 0.003))[:, None]
    Xf = smooth(gw) - lin(off)
    bf = lin(bdg)
    rep["smooth_vs_flat_mm_max"] = round(float(np.linalg.norm(Xf - lin(gw - off), axis=1).max() * 1000), 3)
    Mf = np.stack([smooth(x) for x in MT]) if len(MT) < 4 else smooth(MT.transpose(1, 0, 2).reshape(n0, -1)).reshape(N, len(MT), 3).transpose(1, 0, 2)
    Fa = Fall

    def normals(X):
        fn = np.cross(X[Fa[:, 1]] - X[Fa[:, 0]], X[Fa[:, 2]] - X[Fa[:, 0]])
        n = np.zeros((N, 3))
        [np.add.at(n, Fa[:, r], fn) for r in range(3)]
        return n / np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None]

    nf_ = normals(Xf)
    # ---- shortening of the skin across a line, per frame, from the original face mesh
    f0 = F[(G["skin_exterior"] & z["patch"])[F].all(1)]
    cT = T[f0].mean(1)

    def shorten(ids, d, ts):
        f = f0[ids]
        a, b = gw[f[:, 1]] - gw[f[:, 0]], gw[f[:, 2]] - gw[f[:, 0]]
        n = np.cross(a, b)
        A_ = np.linalg.norm(n, axis=1)
        n /= A_[:, None]
        v = d - (n @ d)[:, None] * n
        v /= np.linalg.norm(v, axis=1)[:, None]
        aa, ab, bb, r1, r2 = (a * a).sum(1), (a * b).sum(1), (b * b).sum(1), (v * a).sum(1), (v * b).sum(1)
        D_ = aa * bb - ab**2
        x = (r1 * bb - r2 * ab) / D_
        y = (r2 * aa - r1 * ab) / D_
        da, db = MT[:, f[:, 1]] - MT[:, f[:, 0]], MT[:, f[:, 2]] - MT[:, f[:, 0]]
        o = v + np.einsum("tk,kfa->tfa", ts, x[:, None] * da + y[:, None] * db)
        return 1 - (np.linalg.norm(o, axis=2) * A_).sum(1) / A_.sum()

    HALF = 2.6
    AM = {}
    names, TG, WG, ST = [], [], [], []
    for (nm, p, lam, ax, en, own), q in zip(lines, L3):
        qq = np.stack([np.interp(np.linspace(0, 1, 4000), np.linspace(0, 1, len(q)), q[:, k]) for k in range(3)], 1)
        ee = np.interp(np.linspace(0, 1, 4000), np.linspace(0, 1, len(en)), en)
        d, i = cKDTree(qq).query(Tt)
        h = np.zeros(N)
        k = usedv & (d < lam * 1.1)
        sf_ = 1.6 if "glab" in nm or "side_g" in nm or "cheek" in nm else 1.0  # the folds between the brows and of the cheeks are rounder and wider than those of the forehead
        # a narrow crease with a soft shoulder, and the skin between two creases bulges out
        h[k] = (
            (
                -SHARP * np.exp(-d[k] / (WIDTH * sf_))
                - (1 - SHARP) * np.exp(-((d[k] / 1.7) ** 2))
                + 0.5 * np.exp(-(((d[k] - lam * 0.42) / (lam * 0.27)) ** 2))
            )
            * ee[i[k]]
            * sm((bf[k] - 0.001) / 0.007)
            * sm((REG - 1 - d[k]) / 2)
        )
        if own is not None:
            if own not in names:
                continue
        else:
            ids = np.flatnonzero(cKDTree(qq[ee > 0.3]).query(cT)[0] < 7.0)
            e_ = shorten(ids, ax, wt)
            e_ = np.maximum(e_, 0)
            A = FOLD * lam * scale / np.pi * np.sqrt(e_) * sm((e_ - 0.015) / 0.07)
            A = gaussian_filter1d(
                A, EASE * fps / 24, mode="nearest"
            )  # EASE: skin follows the muscles with a small delay-free softening, in frames of a 24 fps clip; mm; the skin shortens a few per cent before it folds
        if own is None:
            if A.max() < 0.02:
                rep.setdefault("unused", []).append(nm)
                continue
            AM[nm] = A.max() / lam
            names.append(nm)
            TG.append(np.zeros((N, 3), "f4"))
            WG.append(A / A.max())
            rep[nm] = dict(
                shortening_max=round(float(e_.max()), 3), depth_mm_max=round(float(A.max() * (-h.min() + h.max())), 2), frame=int(A.argmax())
            )
        gi = names.index(own or nm)
        TG[gi] += (nf_ * h[:, None] * AM[own or nm] * lam / 1000).astype("f4")
        # strip of skin around the line for the darker colour inside the fold: vertices, distance to the line, strength along it, nearest line point
        sel = (d[Fa] < HALF * sf_).all(1) & (ee[i[Fa]].max(1) > 0.02)
        sv_ = np.unique(Fa[sel])
        jj = i[sv_]
        dl, kl = cKDTree(Tt[usedv]).query(qq[jj], k=3)
        wl = 1 / np.maximum(dl, 0.02)
        wl /= wl.sum(1, keepdims=True)
        ku = np.flatnonzero(usedv)[kl]
        ST.append(
            (gi, Fa[sel], sv_, d[sv_] / sf_, np.clip(ee[jj], 0, 1) * (1.0 if sf_ == 1 else 0.8 if own else 0.97), (Xf[ku] * wl[..., None]).sum(1))
        )
    if not names:  # a calm clip folds nothing
        shutil.copyfile(src, out)
        rep["wrinkle_targets"] = 0
        say(json.dumps(rep))
        return rep
    TG = np.stack(TG)
    WG = np.stack(WG, 1)
    K = len(MT)
    n_ = len(names)
    # ---- write: the skin primitive is replaced, every other primitive of the mesh gets the same number of (empty) targets
    d, b = load(src)
    w = Writer(d, b)
    mi = next(i for i, x in enumerate(d["meshes"]) if x.get("name") == "gnm_face")
    me = d["meshes"][mi]
    pi = next(i for i, x in enumerate(me["primitives"]) if d["materials"][x["material"]].get("name") == "gnm_face")
    p = me["primitives"][pi]
    at = p["attributes"]
    assert len(p["targets"]) == K
    key = np.c_[Fp.reshape(-1), np.round(tu.reshape(-1, 2) * 1e6).astype(int)]
    uq = np.unique(key, axis=0)
    old = {k: accessor(d, b, i) for k, i in at.items()}
    assert len(uq) == len(old["POSITION"]) and np.allclose((gw - off)[uq[:, 0]], old["POSITION"], atol=1e-5)
    nj = len(d["skins"][0]["joints"])
    JW = np.zeros((n0, nj))
    No = np.zeros((n0, 3))
    for a_, b_ in (("JOINTS_0", "WEIGHTS_0"), ("JOINTS_1", "WEIGHTS_1")):
        for q in range(4):
            JW[uq[:, 0], old[a_][:, q].astype(int)] = 0
    for a_, b_ in (("JOINTS_0", "WEIGHTS_0"), ("JOINTS_1", "WEIGHTS_1")):
        for q in range(4):
            x = old[b_][:, q]
            ok = x > 0
            JW[uq[ok, 0], old[a_][ok, q].astype(int)] = x[ok]
    No[uq[:, 0]] = old["NORMAL"]
    Nf = lin(No)
    Nf /= np.maximum(np.linalg.norm(Nf, axis=1), 1e-9)[:, None]
    a_ = (sm((REG - 1.5 - dT) / 3) * (np.arange(N) >= 0))[:, None]
    Nf = Nf * (1 - a_) + nf_ * a_
    Nf /= np.maximum(np.linalg.norm(Nf, axis=1), 1e-9)[:, None]
    JW = lin(JW)
    o = np.argsort(-JW, 1)[:, :8]
    ow = np.take_along_axis(JW, o, 1)
    ow /= np.maximum(ow.sum(1, keepdims=True), 1e-9)
    key = np.c_[Fa.reshape(-1), np.round(Ua.reshape(-1, 2) * 1e6).astype(int)]
    uq, inv = np.unique(key, axis=0, return_inverse=True)
    vi = uq[:, 0]
    jt = old["JOINTS_0"].dtype
    AB, EB = 34962, 34963
    p["attributes"] = {
        "POSITION": w.accessor(Xf[vi].astype("f4"), "VEC3", AB, True),
        "NORMAL": w.accessor(Nf[vi].astype("f4"), "VEC3", AB),
        "TEXCOORD_0": w.accessor((uq[:, 1:] / 1e6).astype("f4"), "VEC2", AB),
        "JOINTS_0": w.accessor(o[vi, :4].astype(jt), "VEC4", AB),
        "WEIGHTS_0": w.accessor(ow[vi, :4].astype("f4"), "VEC4", AB),
        "JOINTS_1": w.accessor(o[vi, 4:].astype(jt), "VEC4", AB),
        "WEIGHTS_1": w.accessor(ow[vi, 4:].astype("f4"), "VEC4", AB),
    }
    p["indices"] = w.accessor(inv.reshape(-1).astype("u4"), "SCALAR", EB)
    p["targets"] = [{"POSITION": w.accessor(x[vi].astype("f4"), "VEC3", AB, True)} for x in Mf] + [
        {"POSITION": w.accessor(x[vi], "VEC3", AB, True)} for x in TG
    ]
    for i, x in enumerate(me["primitives"]):
        if i != pi:
            zr = w.accessor(np.zeros((d["accessors"][x["attributes"]["POSITION"]]["count"], 3), "f4"), "VEC3", AB, True)
            x["targets"] += [{"POSITION": zr}] * n_
    # ---- the colour inside the folds: per fold one see-through strip lying 0.05 mm on the skin; its opacity is animated together with the depth
    # (KHR_animation_pointer). A viewer without that extension leaves the strip invisible and shows the relief only, but F3D (VTK)
    # then drops the whole animation: without `colour` there are no strips. Absolute scale: full colour at REF shortening
    FA = []
    if colour:
        REF = 0.16
        TOP = 1.15
        LIFT = 5e-5
        byl = {}
        for li, fs_, v_, d_, e_, xl in ST:
            byl.setdefault(li, []).append((fs_, v_, d_, e_))
        so = [v_ for q in byl.values() for _, v_, _, _ in q]
        v_ = np.concatenate(so)
        im = np.asarray(Image.open(folder + "/face_albedo.png").convert("RGB")).astype(float) / 255
        cv_ = cu[v_]
        H_, W_ = im.shape[:2]
        sc_ = im[np.clip((cv_[:, 1] * H_).astype(int), 0, H_ - 1), np.clip((cv_[:, 0] * W_).astype(int), 0, W_ - 1)]
        sc_ = np.median(sc_, 0)
        tl = lambda c: np.where(c < 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
        ts = lambda c: np.where(c < 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)
        col = ts(tl(sc_) * np.array([0.48, 0.28, 0.24]))
        n_t = 128
        dd_ = (np.arange(n_t) + 0.5) / n_t * HALF
        ey = 1 - (np.arange(n_t) + 0.5) / n_t
        al = (
            SHADE
            * (0.5 * np.exp(-((dd_ / 0.4) ** 2)) + 0.3 * np.exp(-((dd_ / 0.9) ** 2)) + 0.2 * np.exp(-((dd_ / 1.8) ** 2)))
            * sm((HALF - dd_) / 0.5)[None]
            * ey[:, None]
        )
        al = al * TOP
        Image.fromarray((np.dstack([np.broadcast_to(col, (n_t, n_t, 3)), al]) * 255 + 0.5).astype("u1"), "RGBA").save(out[:-4] + "_crease.png")
        tex_ = w.png(Image.open(out[:-4] + "_crease.png"))
        rl = {}
        ns_ = nf_n = 0
        for li in range(n_):
            base = 0
            P_, U_, I_ = [], [], []
            for fs_, v_, d_, e_ in byl[li]:
                re = np.full(N, -1)
                re[v_] = base + np.arange(len(v_))
                I_.append(re[fs_])
                base += len(v_)
                P_.append(v_)
                U_.append(np.stack((np.clip(d_ / HALF, 0, 1) * 0.98 + 0.01, 1 - (e_ * 0.98 + 0.01)), 1))
            v_ = np.concatenate(P_)
            rel = float(AM[names[li]] * np.pi / (FOLD * scale * np.sqrt(REF)))
            rl[names[li]] = round(rel, 2)
            ns_ += len(v_)
            nf_n += sum(map(len, I_))
            d["materials"].append(
                {
                    "name": "skin_fold_" + names[li],
                    "alphaMode": "BLEND",
                    "pbrMetallicRoughness": {
                        "baseColorFactor": [1.0, 1.0, 1.0, 0.0],
                        "baseColorTexture": {"index": tex_},
                        "roughnessFactor": 0.8,
                        "metallicFactor": 0.0,
                    },
                }
            )
            FA.append((len(d["materials"]) - 1, np.clip(WG[:, li] * rel / TOP, 0, 1)))
            me["primitives"].append(
                {
                    "mode": 4,
                    "material": len(d["materials"]) - 1,
                    "attributes": {
                        "POSITION": w.accessor((Xf[v_] + nf_[v_] * LIFT).astype("f4"), "VEC3", AB, True),
                        "NORMAL": w.accessor(nf_[v_].astype("f4"), "VEC3", AB),
                        "TEXCOORD_0": w.accessor(np.concatenate(U_).astype("f4"), "VEC2", AB),
                        "JOINTS_0": w.accessor(o[v_, :4].astype(jt), "VEC4", AB),
                        "WEIGHTS_0": w.accessor(ow[v_, :4].astype("f4"), "VEC4", AB),
                        "JOINTS_1": w.accessor(o[v_, 4:].astype(jt), "VEC4", AB),
                        "WEIGHTS_1": w.accessor(ow[v_, 4:].astype("f4"), "VEC4", AB),
                    },
                    "indices": w.accessor(np.concatenate(I_).reshape(-1).astype("u4"), "SCALAR", EB),
                    "targets": [{"POSITION": w.accessor(x[v_].astype("f4"), "VEC3", AB, True)} for x in Mf]
                    + [{"POSITION": w.accessor(x[v_].astype("f4"), "VEC3", AB, True)} for x in TG],
                }
            )
        rep.update(
            fold_strength=rl,
            strip_vertices=ns_,
            strip_faces=nf_n,
            fold_rgb=(col * 255).round().astype(int).tolist(),
            skin_rgb=(sc_ * 255).round().astype(int).tolist(),
        )
    me["weights"] = [0.0] * (K + n_)
    me.setdefault("extras", {})["targetNames"] = [f"expr_{i:03d}" for i in range(K)] + ["wrinkle_" + x for x in names]
    an = d["animations"][0]
    ch = next(c for c in an["channels"] if c["target"]["path"] == "weights")
    s = an["samplers"][ch["sampler"]]
    ow_ = accessor(d, b, s["output"]).reshape(-1, K)
    nf0 = len(ow_)
    fr, share = timing(nf0, start, frames_in_clip or len(wt), round(fps))
    ww = WG[fr] * share[:, None]
    assert np.allclose(ow_, wt[fr] * share[:, None], atol=1e-5)
    s["output"] = w.accessor(np.c_[ow_, ww].astype("f4").reshape(-1), "SCALAR")
    for mi, al_ in FA:
        v4 = np.ones((nf0, 4), "f4")
        v4[:, 3] = al_[fr] * share
        an["samplers"].append({"input": s["input"], "interpolation": "LINEAR", "output": w.accessor(v4, "VEC4")})
        an["channels"].append(
            {
                "sampler": len(an["samplers"]) - 1,
                "target": {
                    "path": "pointer",
                    "extensions": {"KHR_animation_pointer": {"pointer": f"/materials/{mi}/pbrMetallicRoughness/baseColorFactor"}},
                },
            }
        )
    if FA:
        d["extensionsUsed"] = sorted({*d.get("extensionsUsed", []), "KHR_animation_pointer"})
    # drop the data of the replaced primitive
    use = set()

    def walk(x):
        if isinstance(x, dict):
            [walk(v) for v in x.values()]
        elif isinstance(x, list):
            [walk(v) for v in x]

    for me_ in d["meshes"]:
        for q in me_["primitives"]:
            use |= {q["indices"], *q["attributes"].values(), *[v for t in q.get("targets", []) for v in t.values()]}
    for a_ in d["animations"]:
        use |= {v for s_ in a_["samplers"] for v in (s_["input"], s_["output"])}
    use |= {s_["inverseBindMatrices"] for s_ in d["skins"]}
    am = {o_: i for i, o_ in enumerate(sorted(use))}
    acs = [d["accessors"][i] for i in sorted(use)]
    vs = sorted({a_["bufferView"] for a_ in acs} | {i["bufferView"] for i in d["images"]})
    vm = {o_: i for i, o_ in enumerate(vs)}
    nb = bytearray()
    nv = []
    for i in vs:
        v = dict(d["bufferViews"][i])
        o_ = v.get("byteOffset", 0)
        data = b[o_ : o_ + v["byteLength"]]
        nb += b"\0" * (-len(nb) % 4)
        v["byteOffset"] = len(nb)
        nb += data
        nv.append(v)
    for a_ in acs:
        a_["bufferView"] = vm[a_["bufferView"]]
    for i in d["images"]:
        i["bufferView"] = vm[i["bufferView"]]
    for me_ in d["meshes"]:
        for q in me_["primitives"]:
            q["indices"] = am[q["indices"]]
            q["attributes"] = {k: am[v] for k, v in q["attributes"].items()}
            q.update({"targets": [{k: am[v] for k, v in t.items()} for t in q["targets"]]} if "targets" in q else {})
    for a_ in d["animations"]:
        for s_ in a_["samplers"]:
            s_["input"], s_["output"] = am[s_["input"]], am[s_["output"]]
    for s_ in d["skins"]:
        s_["inverseBindMatrices"] = am[s_["inverseBindMatrices"]]
    d["accessors"], d["bufferViews"] = acs, nv
    w.b = nb
    w.save(out)
    rep.update(wrinkle_targets=n_, file_mb=round(len(nb) / 1e6, 1))
    say(json.dumps(rep))
    return rep
