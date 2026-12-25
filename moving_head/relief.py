"""Locks on the smooth hair body. The generated lumps are smoothed away, and with them everything that makes an outline look like hair. The portraits show the locks:
light hair is on top, the dark gaps between the locks lie deeper. How deep, the outline of the same hair in the portraits tells."""

import cv2
import numpy as np
from scipy.spatial import cKDTree

FINE, COARSE = 1.5, 7.0  # mm: what is smaller is the business of the strands, what is larger that of the hair body
ROUND = 10.0  # mm: the outline without locks
MOST = 7.0  # mm from the bottom of a gap to the top of a lock
EDGE = 0.012  # m: towards its edge the hair lies flat on the skin
LOOSE = 0.3  # share of the strands of fully curly hair that stand out on their own
BELOW = 0.45  # so much of the relief goes inwards, which keeps the volume
FURTHEST = 0.012  # m: so far the hair body goes to the outline of a portrait
smooth = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))


def waves(figure, hair, px):
    """How far the outline of the hair goes in and out, in mm from valley to top. figure, hair: masks; px: pixels per mm"""
    fine, round_ = (cv2.GaussianBlur(figure.astype("f4"), (0, 0), s * px) > 0.5 for s in (1.0, ROUND))
    edge = fine & (cv2.erode(fine.astype("u1"), np.ones((3, 3))) == 0)  # the last pixels inside
    size = 2 * int(3 * px) + 1
    edge &= cv2.dilate((hair & figure).astype("u1"), np.ones((size, size))) > 0
    m = int(3 * ROUND * px)
    edge[:, :3] = edge[:, -3:] = edge[-3:] = edge[:3] = False
    if edge.sum() < m:
        return 0.0
    far = lambda x: cv2.distanceTransform(x.astype("u1"), cv2.DIST_L2, 5)
    out = np.where(round_, 0.5 - far(round_), far(~round_) - 0.5)[edge] / px  # from the middle between two pixels
    return float(np.percentile(out, 92) - np.percentile(out, 8))


def heights(picture, hair, px):
    """0 (gap) to 1 (top of a lock) for every pixel of the hair; 0.5 where nothing shows. Only the light of the hair itself counts, and only against what is around it."""
    light = np.log(picture @ np.array([0.3, 0.59, 0.11], "f4") + 0.04).astype("f4")
    w = hair.astype("f4")

    def blur(x, mm):
        return cv2.GaussianBlur(x * w, (0, 0), mm * px) / np.maximum(cv2.GaussianBlur(w, (0, 0), mm * px), 1e-4)

    band = blur(light, FINE) - blur(light, COARSE)
    usual = np.sqrt(blur(band**2, 3 * COARSE))
    return np.where(hair, 0.5 + 0.5 * np.tanh(band / (usual + 0.03)), 0.5).astype("f4")


def moves(height, edge, room, depth):
    """How far every point of the hair body goes outwards, m. height: see above; edge: m to the edge of the hair; room: m to what lies below; depth: m from gap to top"""
    m = depth * (height - BELOW - 0.05) * smooth(edge / EDGE)
    return np.maximum(m, -0.5 * np.minimum(room, 2 * BELOW * depth + depth * 0.1))


def to_outline(points, normals, views, spread=0.018, rounds=4):
    """How far every point of the hair body goes along its normal, m, so that its outline is that of the portraits: the generated hair has dents and corners that the photographed hair does
    not have. views: (points -> pixels, how much each normal faces the camera, what is outside the figure in the portrait, pixels per mm). Only points on the outline know
    the answer; it fades out over `spread` away from them."""
    far = lambda a: cv2.distanceTransform(np.pad(a.astype("u1"), 1, constant_values=1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    goal = []
    for project, facing, outside, px in views:
        even = cv2.GaussianBlur(outside.astype("f4"), (0, 0), 3 * px) > 0.5
        goal.append(np.where(even, 0.5 - far(even), far(~even) - 0.5) / px / 1000)  # m to the outline of the portrait, outwards
    moved = np.zeros(len(points))
    for _ in range(rounds):  # what lies in a dent comes to the outline only when what is beside it has moved
        body = points + normals * moved[:, None]
        where, gap = [], []
        for (project, facing, outside, px), way in zip(views, goal):
            h, w = outside.shape
            x, y = np.clip(np.round(project(body)).astype(int), 0, (w - 1, h - 1)).T
            own = np.zeros((h, w), "u1")
            own[y, x] = 1
            size = 2 * int(2 * px) + 1
            own = far(cv2.morphologyEx(own, cv2.MORPH_CLOSE, np.ones((size, size), "u1")))[y, x]
            ok = (own < 1.5 * px) & (np.abs(facing) < 0.3) & (x > 2) & (x < w - 3) & (y > 2) & (y < h - 3) & (np.abs(way[y, x]) < 3 * FURTHEST)
            where.append(points[ok])
            gap.append((way[y, x] - (own - 0.5) / px / 1000)[ok])
        where, gap = np.concatenate(where), np.concatenate(gap)
        if len(where) < 50:
            break
        # one value per 4 mm of outline, or a part with many points would outvote the others
        cell = np.unique(np.round(where / 0.004).astype(int), axis=0, return_inverse=True)[1].ravel()
        n = np.bincount(cell)
        where = np.stack([np.bincount(cell, where[:, k]) / n for k in range(3)], 1)
        gap = np.bincount(cell, gap) / n
        d, j = cKDTree(where).query(points, k=min(16, len(where)), workers=8)
        w = np.exp(-((d / (spread / 3)) ** 2)) + 1e-12
        moved = np.clip(moved + (w * gap[j]).sum(1) / w.sum(1) * np.exp(-((d[:, 0] / spread) ** 2)), -FURTHEST, FURTHEST)
    return moved


def untorn(before, after, edges, mean, times=2.5, rounds=60):
    """Points that were moved along their normals, without the places where neighbours went apart: in a narrow crease the normals point every way, and the surface would stand out as a
    torn lump. There a point goes the way of its neighbours. edges: pairs of points; mean: gives every point the mean of its neighbours"""
    move = after - before
    length = np.linalg.norm(before[edges[:, 0]] - before[edges[:, 1]], axis=1)
    most = times * np.maximum(length, np.median(length))
    for _ in range(rounds):
        now = before + move
        wide = np.linalg.norm(now[edges[:, 0]] - now[edges[:, 1]], axis=1) > most
        if not wide.any():
            break
        torn = np.zeros(len(before))
        torn[edges[wide]] = 1
        for _ in range(3):
            torn = np.where(mean(torn) > 0, 1.0, torn)
        move = np.where(torn[:, None] > 0, 0.3 * move + 0.7 * mean(move), move)
    return before + move
