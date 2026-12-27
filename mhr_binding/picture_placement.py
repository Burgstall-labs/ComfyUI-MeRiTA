"""Size and place the character by its own front view.

The surface fit compares a dressed character with the unclothed MHR body and makes up for hair, shoes and loose clothes by
shrinking the character, which leaves the shoulder joints on its surface. The rest pose already matches the front view through
its camera, so the character must cover the same picture. The surface fit still supplies the rotation and the depth, once more when the
size is known: a character that was fitted too small leans to fill the body."""
import numpy as np
from scipy import ndimage
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

from .correspondence import turn_to_body

CAMERA_FROM_MHR = np.array((1., -1., -1.))
MASK_THRESHOLD = .08  # colour distance from the border, as the rest pose detection uses
KEPT_ROWS = .9  # white shoes do not show on a white sheet
MASK_SIDE, SAMPLES = 640, 200_000
MIN_OVERLAP = .85  # this tells a picture of something else
MAX_SCALE_CHANGE = .5  # hair as wide as the shoulders shrinks the surface fit by a quarter


def _figure_mask(picture):
    border = np.concatenate((picture[0], picture[-1], picture[:, 0], picture[:, -1]))
    labels, count = ndimage.label(np.linalg.norm(picture - np.median(border, 0), axis=2) > MASK_THRESHOLD)
    if not count:
        return labels > 0
    return ndimage.binary_fill_holes(labels == 1 + np.argmax(ndimage.sum_labels(labels > 0, labels, range(1, count + 1))))


def _silhouette(pixels, shape):
    mask = np.zeros(shape, dtype=bool)
    x, y = np.rint(pixels).astype(np.int64).T
    inside = (x >= 0) & (x < shape[1]) & (y >= 0) & (y < shape[0])
    mask[y[inside], x[inside]] = True
    return ndimage.binary_fill_holes(ndimage.binary_closing(mask, np.ones((3, 3), dtype=bool)))


def place_by_picture(vertices, person, picture):
    """Return (4x4 matrix, report): the uniform scale and shift across the view that lay ``vertices`` over the figure in ``picture``.

    ``vertices`` are in the MHR frame, ``person`` is the pose fitted to ``picture``, an (H, W, 3) array of 0..1 on a plain
    background. A picture the character cannot be matched to is not used."""
    step = -(-max(picture.shape[:2]) // MASK_SIDE)
    mask = _figure_mask(np.asarray(picture, dtype=np.float64))[::step, ::step]
    rows = np.flatnonzero(mask.any(1))
    if not len(rows):
        return np.eye(4), {"status": "kept", "reason": "no figure was found in the front view"}
    kept = slice(0, rows[0] + int(KEPT_ROWS * (rows[-1] - rows[0])) + 1)

    focal = float(np.asarray(person["focal_length"]).reshape(-1)[0])
    cam_t = np.asarray(person["pred_cam_t"], dtype=np.float64).reshape(3)
    x, y, z = np.asarray(person["pred_keypoints_3d"], dtype=np.float64)[0] + cam_t
    principal = np.asarray(person["pred_keypoints_2d"], dtype=np.float64)[0] - focal * np.array((x, y)) / z
    points = np.asarray(vertices, dtype=np.float64)[::-(-len(vertices) // SAMPLES)] * CAMERA_FROM_MHR + cam_t
    center = np.array((0., 0., np.median(points[:, 2])))

    def overlap(change):
        moved = center + change[0] * (points - center) + (change[1], change[2], 0.)
        drawn = _silhouette((principal + focal * moved[:, :2] / moved[:, 2:]) / step, mask.shape)[kept]
        return (drawn & mask[kept]).sum() / (drawn | mask[kept]).sum()

    best = min((minimize(lambda change: -overlap(change), (scale, 0., 0.), method="Powell", options={"xtol": 1e-4, "ftol": 1e-6})
                for scale in (.95, 1., 1.06)), key=lambda result: result.fun)
    before, after = float(overlap((1., 0., 0.))), float(-best.fun)
    scale, shift = float(best.x[0]), np.array((best.x[1], best.x[2], 0.))
    if after < MIN_OVERLAP or abs(scale - 1.) > MAX_SCALE_CHANGE:
        return np.eye(4), {"status": "kept", "reason": "the character does not match the figure in the front view", "scale": scale, "overlap": [before, after]}
    matrix = np.eye(4)
    matrix[:3, :3] *= scale
    matrix[:3, 3] = (center * (1. - scale) + shift + (scale - 1.) * cam_t) * CAMERA_FROM_MHR
    return matrix, {"status": "placed", "scale": scale, "shift_m": shift[:2].tolist(), "overlap": [before, after]}


def place_character(vertices, mhr_source, person, picture):
    """Return (4x4 matrix, report): size, position and lean of a character that was fitted to the surface of ``mhr_source``."""
    vertices = np.asarray(vertices, dtype=np.float64)
    placement, report = place_by_picture(vertices, person, picture)
    if report["status"] != "placed":
        return placement, report
    turn = turn_to_body(vertices @ placement[:3, :3].T + placement[:3, 3], mhr_source) @ placement
    again, turned = place_by_picture(vertices @ turn[:3, :3].T + turn[:3, 3], person, picture)
    if turned["status"] != "placed":
        return placement, report
    matrix = again @ turn
    scale = float(np.cbrt(np.linalg.det(matrix[:3, :3])))
    return matrix, {**report, "scale": scale, "overlap": [report["overlap"][0], turned["overlap"][1]],
                    "turned_deg": Rotation.from_matrix(matrix[:3, :3] / scale).as_rotvec(degrees=True).round(2).tolist()}
