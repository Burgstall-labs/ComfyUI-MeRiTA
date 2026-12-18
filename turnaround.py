"""Split a 1x4 turnaround sheet and frame its views for Pixal3D multiview conditioning.

View order on the sheet: front, character's right side (nose to image right), back, character's left side (nose to image left).
"""
import logging

import numpy as np
import torch
import torch.nn.functional as F

VIEWS = ("front", "right", "back", "left")
MIN_ARM_ANGLE = 30.  # degrees from vertical; arms near 20 degrees fuse the armpits and tear when animated
REFRAMED_HEIGHT = 870  # figure height in the 1024 canvas of the sheets the recipe was tuned on


def _background(rgb):
    border = np.concatenate((rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]))
    median = np.median(border, axis=0)
    if np.percentile(np.max(np.abs(border.astype(np.int16) - median), axis=1), 90) > 18:
        raise ValueError("The character sheet needs a plain, uniform background up to its edges.")
    return median.astype(np.int16)


def _column_runs(columns, min_width):
    edges = np.flatnonzero(np.diff(np.r_[0, columns.astype(np.int8), 0]))
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2]) if b - a >= min_width]


def split_sheet(rgb):
    """Four native-scale square views (HxHx3 uint8) centred on the waist; no resampling."""
    height, width, _ = rgb.shape
    if height < 256 or width < 256:
        raise ValueError(f"The character sheet is too small ({width}x{height}).")
    background = _background(rgb)
    white = bool(np.all(background >= 250))
    if white:
        foreground = rgb.min(axis=2) < 235
        runs = _column_runs(foreground.any(axis=0), 21)
    else:
        foreground = np.max(np.abs(rgb.astype(np.int16) - background), axis=2) > 18
        runs = _column_runs(foreground.sum(axis=0) >= max(8, height // 100), max(24, height // 40))
    if len(runs) != 4:
        raise ValueError(f"Found {len(runs)} separate figures on the sheet, expected exactly 4 side by side: "
                         "front, right, back, left, with empty background between them.")
    if not white and min(b[0] - a[1] for a, b in zip(runs, runs[1:])) < max(12, height // 80):
        raise ValueError("The figures on the sheet are too close to each other; leave empty background between them.")
    views = []
    for name, (x0, x1) in zip(VIEWS, runs):
        mask = foreground[:, x0:x1]
        rows = np.flatnonzero(mask.any(axis=1))
        top, bottom = int(rows[0]), int(rows[-1])
        if bottom - top < height // 4:
            raise ValueError(f"The {name} figure is too short for a full-body view.")
        waist = mask[top + int(.40 * (bottom - top)):top + int(.55 * (bottom - top))]
        xs = np.nonzero(waist)[1]
        if not len(xs):
            raise ValueError(f"The {name} figure has no body at waist height.")
        if not white:
            xs = np.unique(xs)
        shift = int(round(height / 2 - (x0 + float(np.median(xs)))))
        if x0 + shift < 0 or x1 + shift > height:
            raise ValueError(f"The {name} figure is wider than the sheet is tall; widen the margins above and below the figures.")
        view = np.full((height, height, 3), 255, dtype=np.uint8)
        panel = rgb[:, x0:x1]
        view[:, x0 + shift:x1 + shift] = np.where(mask[..., None], panel, 255) if white else panel
        views.append(view)
    return views


def front_arm_angles(mask):
    """Angle from vertical of each arm in a front mask, fitted on 30-45% of the figure height; None if not separated."""
    m = mask[0].detach().cpu().numpy() > .5
    rows = np.flatnonzero(m.any(1))
    top, height = rows[0], rows[-1] - rows[0]
    samples = {0: [], -1: []}
    for y in range(top + int(.30 * height), top + int(.45 * height)):
        edges = np.flatnonzero(np.diff(np.r_[0, m[y].astype(int), 0]))
        spans = [(a, b) for a, b in zip(edges[::2], edges[1::2]) if b - a > 2]
        if len(spans) >= 3:
            for side in samples:
                samples[side].append((y, (spans[side][0] + spans[side][1]) / 2))
    angles = []
    for side in samples:
        if len(samples[side]) < 6:
            angles.append(None)
            continue
        y, x = np.array(samples[side]).T
        angles.append(float(np.degrees(np.arctan(abs(np.polyfit(y, x, 1)[0])))))
    return angles


def frame_views(images, masks, canvas_size, top_margin):
    """Masked views on one shared canvas: highest figure pixel at top_margin, centred horizontally, one common scale."""
    rows = [torch.nonzero((mask[0] > .5).any(1)) for mask in masks]
    if any(len(r) == 0 for r in rows):
        raise ValueError("Background removal found no character in one of the views.")
    top, bottom = min(int(r[0]) for r in rows), max(int(r[-1]) for r in rows) + 1
    scale = 1.
    if bottom - top > canvas_size - top_margin:
        scale = REFRAMED_HEIGHT / 1024 * canvas_size / (bottom - top)
        size = [round(images[0].shape[1] * scale)] * 2
        images = [F.interpolate(i.movedim(-1, 1), size=size, mode="bicubic", antialias=True).movedim(1, -1).clamp(0, 1) for i in images]
        masks = [F.interpolate(m[:, None], size=size, mode="bilinear", antialias=True)[:, 0] for m in masks]
        top = min(int(torch.nonzero((m[0] > .5).any(1))[0]) for m in masks)
    offset_y = top_margin - top
    framed = []
    for image, mask in zip(images, masks):
        h, w = image.shape[1:3]
        offset_x = (canvas_size - w) // 2
        body = torch.zeros((1, canvas_size, canvas_size, 3), dtype=image.dtype, device=image.device)
        # rows and columns outside the canvas hold only removed background
        y0, y1 = max(0, offset_y), min(canvas_size, offset_y + h)
        x0, x1 = max(0, offset_x), min(canvas_size, offset_x + w)
        body[:, y0:y1, x0:x1] = (image * mask.clamp(0, 1)[..., None])[:, y0 - offset_y:y1 - offset_y, x0 - offset_x:x1 - offset_x]
        framed.append(body)
    angles = front_arm_angles(masks[0])
    open_armpits = all(a is not None and a >= MIN_ARM_ANGLE for a in angles)
    if not open_armpits:
        logging.warning("MeRiTA: the front view arms are closer than %d degrees to the torso (%s); armpits may tear when animated. "
                        "Use a sheet with the arms about 55 degrees out.", MIN_ARM_ANGLE, angles)
    return framed, {"scale": scale, "offset_xy": [(canvas_size - images[0].shape[2]) // 2, offset_y],
                    "front_arm_angle_deg": angles, "open_armpits": open_armpits}
