"""Skin of the neck between hair, face and garment, coloured from the side and back portraits.

The generator often paints the neck in blotches or in the colour of the hair. The portraits decide what is skin and what is garment
(known by the colour of the shoulders); only within a few millimetres of the collar does the colour of the surface decide, because
the collar of the model is not exactly where the photographed one is. Old hair that the new hair body leaves bare gets the
photographed hairline, so that the hair fades into the skin as in the portraits."""

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt as edt
from scipy.spatial import cKDTree

COLLAR = 4.0  # mm, how far the collar of the model may be from the photographed one
sm = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))


def code(c):
    """brightness counts less than hue"""
    return np.stack((c.sum(-1) / 3 * 0.6, (c[..., 0] - c[..., 1]) * 1.6, (c[..., 1] - c[..., 2]) * 1.6), -1)


def distance(palette, x, share=0.0):
    """distance of the colours x to a set of colours, 12th nearest so that single odd samples do not count. share: that part of the set must be as near, when a whole patch of odd samples can be in it"""
    return cKDTree(palette).query(x, k=max(12, round(share * len(palette))), workers=8)[0][:, -1]


def spread(img, mask, weight, sizes=(2, 6, 18, 54, 160)):
    """the picture inside the mask, continued smoothly outside it; weight says how much each pixel counts"""
    out = np.zeros_like(img)
    done = np.zeros(mask.shape, bool)
    m = (mask * weight).astype("f4")
    e = mask.astype("f4")
    for s in sizes:
        k = ~done & (cv2.GaussianBlur(e, (0, 0), s) > 0.15)
        out[k] = (cv2.GaussianBlur(img * m[..., None], (0, 0), s) / np.maximum(cv2.GaussianBlur(m, (0, 0), s), 1e-6)[..., None])[k]
        done |= k
    return np.where(done[..., None], out, img[mask].mean(0))


def disc(r):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(max(r, 1)) + 1,) * 2)


def headwear(top, skin, hair, least=2000, share=0.3):
    """Colours (see code) of the points above the brow that no picture shows as hair, of skin and of the pictured hair. -> which(colours) tells what belongs to a cap or a scarf, or None
    when the head wears nothing: then there is only forehead, some of it in the shadow of the hair, and hair that hangs beside the pictured one. least: points; a cap has 5000, the shadow 400"""
    if min(len(top), len(skin), len(hair)) < 24:
        return None
    # the skin has a patch in the colour of the cap (measured: 9 of 4000 samples near a colour of the cap in one run, 20 in the next), and it must not decide
    near = lambda palette, x: distance(palette, x, 0.02)
    of_skin, of_hair = near(skin, top), near(hair, top)
    wide = lambda x: 3 * np.median(near(x, x))  # how far colours of one thing lie apart
    odd = (of_skin > max(wide(skin), 0.04)) & (of_hair > max(wide(hair), 0.05))
    if odd.sum() < max(least, share * len(top)):
        return None
    worn = top[odd]
    worn = worn[:: max(len(worn) // 4000, 1)]

    def which(colours):
        d = near(worn, colours)
        return (d < 0.6 * near(hair, colours)) & (d < near(skin, colours))

    return which


def up_to_the_head(edges, points, skin, normals, reach=0.015, under=0.0015):
    """The generated peak of a cap ends a few millimetres before the new forehead, and from below one sees through. Strips from its open edges to just under the skin.
    edges: (E, 2) numbers of points; skin, normals: the head. -> (T, 3, 3) corners of the triangles, both sides, and (T, 3) the points whose colour and bones each corner takes"""
    if not len(edges) or not len(skin):
        return np.zeros((0, 3, 3)), np.zeros((0, 3), int)
    d, j = cKDTree(skin).query(points[edges], workers=8)
    k = (d < reach).all(1)
    (a, b), foot = edges[k].T, skin[j[k]] - under * normals[j[k]]
    A, B, C, D = points[a], points[b], foot[:, 1], foot[:, 0]
    corners = np.concatenate([np.stack(x, 1) for x in ((A, B, C), (A, C, D), (B, A, C), (C, A, D))])
    return corners, np.concatenate([np.stack(x, 1) for x in ((a, b, b), (a, b, a), (b, a, b), (b, a, a))])


def garment_in_picture(picture, free, skin, cloth, px):
    """where a portrait shows the garment: free pixels (no hair, ear or background) nearer to the colours of the garment than to those of the skin"""
    small = cv2.GaussianBlur(picture, (0, 0), 0.4 * px)[1::2, 1::2]
    k = free[1::2, 1::2]
    m = np.zeros(k.shape, "u1")
    c = code(small[k])
    m[k] = distance(cloth, c) < distance(skin, c)
    m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, disc(0.75 * px)), cv2.MORPH_CLOSE, disc(1.5 * px))
    return (cv2.resize(m, picture.shape[1::-1], interpolation=cv2.INTER_NEAREST) > 0) & free


def carry_tone(points, before, photo, amount, free):
    """Change of the generated colours (of log(colour + 0.02)) that takes skin which the portraits do not reach to the tone of the painted skin around it.
    amount: how much each point is painted over; free: 0 for points that keep their colour
    It makes nothing lighter than the painted skin is: what the portraits lighten can be a shadow, and the skin beside it is light already"""
    shift = np.zeros((len(points), 3))
    b = np.flatnonzero(amount > 0.7)
    if len(b) < 100:
        return shift
    step = np.clip(np.log(photo[b] + 0.02) - np.log(before[b] + 0.02), -0.6, 0.6)
    t = cKDTree(points[b])
    step = step[t.query(points[b], k=40, workers=8)[1]].mean(1)
    d, j = t.query(points, k=40, workers=8)
    w = 1 / (d + 0.004) ** 2
    far = 1 - sm((d[:, 0] - 0.02) / 0.03)  # a wide area that no portrait shows is no strip
    mean = lambda x: (x[j] * w[..., None]).sum(1) / w.sum(1)[:, None]
    here = np.log(before + 0.02)[cKDTree(points).query(points, k=min(40, len(points)), workers=8)[1]].mean(1)
    step, light = mean(step), lambda x: np.exp(x).mean(1)
    most = np.maximum(light(mean(np.log(photo[b] + 0.02))), light(here))
    return (step - np.maximum(np.log(light(here + step) / most), 0)[:, None]) * (far * free)[:, None]


def neck_paint(P, C, region, is_hair, skin, shoulders, hair, face, views, rng, loose=False):
    """P, C: points of the surface and their colours; region: points that may be repainted, is_hair: which of them are old hair;
    skin, shoulders, hair: points that show what those look like; face: positions (N, 3) of the photographed face, whose surroundings already match it;
    views: list of (name, project(P) -> pixels, facing, seen, picture, hair mask, blocked = background and ears, pixels per mm).
    loose: the hair in the pictures hangs before the neck and does not grow on it; there the skin beside it goes on.
    Returns amount and weights per point, colour(P, weights) for texels, the change of tone for what stays unpainted and a report;
    amount is None when there is nothing to go by"""
    pick = lambda m: rng.choice(np.flatnonzero(m), min(int(m.sum()), 4000), replace=False)
    i = np.flatnonzero(region)
    rep = {"points": len(i)}
    if min(len(i), skin.sum(), shoulders.sum(), hair.sum()) < 500:
        return None, None, None, None, rep
    before, C = C, C.copy()
    L = code(C)
    LS, LC = L[pick(skin)], L[pick(shoulders)]
    ds, dh, dc = (distance(p, L[i]) for p in (LS, L[pick(hair)], LC))
    old = is_hair[i]
    near = cKDTree(P[i]).query(P[i], k=48, workers=8)[1]
    like = ((dc < dh) & (dc < ds) & (~old | (dc < 0.5 * dh))).astype(float)
    side = np.zeros(len(i))  # -1 garment ... 1 skin or hair, as the portraits show it
    total = np.zeros(len(i))
    W = np.zeros((len(P), len(views)))
    see = []
    shown = []
    for k, (name, project, facing, seen, picture, hair_mask, blocked, px) in enumerate(views):
        q = np.round(project(P)).astype(int)
        seen = seen & ((q > 3) & (q < 1020)).all(1)
        q = np.clip(q, 0, 1023)
        s = shoulders & seen & (facing > 0.3) & ~blocked[q[:, 1], q[:, 0]] & ~hair_mask[q[:, 1], q[:, 0]]
        free = (edt(~hair_mask) > 1.5 * px) & (edt(~blocked) > 1.5 * px)
        pic = cv2.GaussianBlur(picture, (0, 0), 0.4 * px)
        s = pick(s) if s.sum() > 300 else []
        worn = code(pic[q[s, 1], q[s, 0]]) if len(s) else LC
        if len(s):
            # shoulders that stand higher than in the portrait land on its skin; those samples say nothing about the garment
            true = distance(LC, worn) < distance(LS, worn)
            worn = worn[true] if true.sum() > 0.5 * len(s) else worn
        cloth = garment_in_picture(picture, free, LS, worn, px)
        depth = np.clip((edt(~cloth) - edt(cloth)) / px / COLLAR, -1, 1)
        w = seen * sm((facing - 0.15) / 0.45) ** 2
        side += w[i] * depth[q[i, 1], q[i, 0]]
        total += w[i]
        W[:, k] = w
        skin_ = free & (edt(~cloth) > px) & (edt(~blocked) > 3 * px)  # not the rim light along the outline
        see.append((project, q, skin_, skin_ if loose else skin_ | ((edt(hair_mask) > px) & (edt(~blocked) > 2 * px)), px))
        shown.append(np.stack((skin_[q[i, 1], q[i, 0]], (edt(~hair_mask) < 1.5 * px)[q[i, 1], q[i, 0]]), 1) & (w[i] > 0.02)[:, None])
    # the portraits seldom agree on where the hair ends: where one of them shows bare skin, the hair of another would only be a smudge
    shown = np.stack(shown, 1)
    bare = (W[i] * shown[..., 0]).max(1, keepdims=True)
    agree = 1.0 - (shown[..., 1] & (bare > 0.5 * W[i]))
    for _ in range(3):
        agree = agree[near[:, :16]].mean(1)
    W[i] *= agree
    rep["hair_only_in_one_view"] = int((agree < 0.5).any(1).sum())
    side = np.where(total > 0.05, side / np.maximum(total, 1e-6), 0)
    v8, v48 = like[near[:, :8]].mean(1), like[near].mean(1)
    # near the collar the surface itself decides; further away it takes a clear majority of garment colour to overrule the portraits
    garment = np.where(side > 0.98, v48 > 0.6, np.where(side < -0.98, v48 > 0.2, v8 > 0.5))
    # the rim of a high collar has the skin of the neck right behind it: what clearly has the colour of the garment and continues it is garment
    clear = ~old & (dc < 0.5 * ds) & (dc < 1.5 * dh)
    for _ in range(6):
        garment |= clear & garment[near[:, :12]].any(1)
    garment = np.maximum(garment[near[:, :6]].mean(1), garment & clear)
    rep["garment"] = round(float((garment > 0.5).mean()), 2)
    # tone: the surroundings of the new face already carry the tone of the character; the sides follow them, the back follows the sides
    good = np.zeros(len(P), bool)
    good[i] = (ds < dc) & (ds < dh) & (garment < 0.1) & ~old
    dface = cKDTree(face).query(P, workers=8)[0] if len(face) else np.full(len(P), 1.0)
    done = np.zeros(len(P), bool)
    layer, tones = [None] * len(views), {}
    for last in (False, True):  # a side that shows too little skin to compare waits for the others and takes their tone
        for k, (view, info) in enumerate(zip(views, see)):
            if info[2].sum() < 100 * info[4] ** 2 or layer[k] is not None:
                continue
            project, q, skin_, known, px = info
            off = edt(~skin_) / px
            t = (good | done) & (W[:, k] > 0.1) & (off[q[:, 1], q[:, 0]] < 1)
            if t.sum() < 150 and not last:
                continue
            close = t & ((dface < 0.025) | done)
            t = close if close.sum() >= 150 else t
            picture = view[4]
            fill = np.where((edt(~known) < 0.5)[..., None], picture, spread(picture, known, skin_ + 0.1))
            if t.sum() >= 150:
                gain = np.exp(np.clip(np.median(np.log(C[t] + 0.02) - np.log(fill[q[t, 1], q[t, 0]] + 0.02), 0), -0.35, 0.35))
                tones[k] = gain
            else:
                gain = np.exp(np.mean([np.log(x) for x in tones.values()], 0)) if tones else np.ones(3)
            rep["tone_" + view[0]] = gain.round(2).tolist()
            m = region & (W[:, k] > 0.3) & (off[q[:, 1], q[:, 0]] < 1)
            C[m] = fill[q[m, 1], q[m, 0]] * gain
            done |= m
            layer[k] = (project, fill * gain.astype("f4"), sm((40 - edt(~known) / px) / 20 if loose else (6 - edt(~known) / px) / 4).astype("f4"))
    W[:, [k for k, x in enumerate(layer) if x is None]] = 0

    def colour(X, w, _old=None):
        """photographed colour of the points X seen with the weights w, and how far to trust it"""
        c, a = np.zeros((len(X), 3)), np.zeros(len(X))
        for k, x in enumerate(layer):
            s = np.flatnonzero(w[:, k] > 1e-3) if x is not None else []
            if not len(s):
                continue
            xy = x[0](X[s]).astype("f4")
            get = lambda im: np.concatenate(
                [
                    cv2.remap(im, a_[None, :, 0], a_[None, :, 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[0]
                    for a_ in np.array_split(xy, len(xy) // 30000 + 1)
                ]
            )
            t = get(x[2]) * w[s, k]
            c[s] += get(x[1]) * t[:, None]
            a[s] += t
        tint = w[:, len(layer) :] if w.shape[1] > len(layer) else 1.0
        return np.clip(c / np.maximum(a, 1e-6)[:, None] * tint, 0, 1), sm(a / np.maximum(w[:, : len(layer)].sum(1), 1e-6) / 0.5)

    # where the painting meets skin that stays as it is, it starts in the colour of that skin and changes over a few centimetres
    tint = np.ones((len(P), 3))
    b = np.flatnonzero(skin & (W.sum(1) > 0.1))
    c, a = colour(P[b], W[b])
    b, c = b[a > 0.8], c[a > 0.8]
    if len(b) >= 100:
        step = np.clip(np.log(before[b] + 0.02) - np.log(c + 0.02), -0.4, 0.4)
        t = cKDTree(P[b])
        step = step[t.query(P[b], k=40, workers=8)[1]].mean(1)
        d, j = t.query(P[i], k=24, workers=8)
        w = 1 / (d + 0.004) ** 2
        tint[i] = np.exp((step[j] * w[..., None]).sum(1) / w.sum(1)[:, None] * np.exp(-((d[:, 0] / 0.03) ** 2))[:, None])
    W = np.hstack((W, tint))
    # right next to the photographed face the surface is only repainted where its colour is clearly another one
    c, a = colour(P[i], W[i])
    other = (np.abs(c - before[i]).max(1) * a)[near].mean(1)
    amount = np.zeros(len(P))
    amount[i] = (
        sm(W[i, : len(layer)].sum(1) / 0.3) * (1 - sm((garment - 0.2) / 0.6)) * np.maximum(sm((dface[i] - 0.001) / 0.005), sm((other - 0.05) / 0.07))
    )
    rep["repainted"] = int((amount > 0.5).sum())
    # also skin that no portrait shows, such as the front of the neck between the two side views, or it stays as a lighter strip
    tone = np.zeros((len(P), 3))
    free = (1 - sm((garment - 0.05) / 0.3)) * ~old * sm((dface[i] - 0.002) / 0.02) * sm((1.5 * np.minimum(dc, dh) - ds) / 0.02)
    tone[i] = carry_tone(P[i], before[i], c, amount[i], free[near[:, :16]].mean(1))
    rep["toned"] = int(((np.abs(tone).max(1) > 0.03) & (amount < 0.5)).sum())
    return amount, W, colour, tone, rep
