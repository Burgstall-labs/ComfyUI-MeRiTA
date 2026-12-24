"""Place and size of the iris, from the ring of landmarks that the detector puts around it in the front portrait."""

import numpy as np
from scipy.spatial.transform import Rotation as Rn

RING = 1.04  # the visible iris is this much wider than the ring of landmarks
SMALLEST, LARGEST = 0.0054, 0.0066  # m


def ring(points):
    """(x, y, radius) of the circle through the points"""
    points = np.asarray(points, float)
    middle = points.mean(0)
    p = points - middle
    a = np.linalg.lstsq(np.c_[2 * p, np.ones(len(p))], (p**2).sum(1), rcond=None)[0]
    return np.array([*(a[:2] + middle), np.sqrt(max(a[2] + a[0] ** 2 + a[1] ** 2, 0))])


def aim(eye, front, target, project, limit=20.0):
    """Rotation of an eyeball about its middle `eye` that brings the iris, at eye + front, to the picture point `target`; at most `limit` degrees."""
    size = np.linalg.norm(front)
    way = front / size
    for _ in range(12):
        across = np.cross([0.0, 1.0, 0.0], way)
        across /= np.linalg.norm(across)
        up = np.cross(way, across)
        at, ax, au = project(eye + size * np.stack((way, way + 1e-3 * across, way + 1e-3 * up)))
        step = np.linalg.lstsq(np.stack((ax - at, au - at), 1) / 1e-3, np.asarray(target, float) - at, rcond=None)[0]
        step *= min(1, 0.2 / max(np.linalg.norm(step), 1e-12))
        way = way + step[0] * across + step[1] * up
        way /= np.linalg.norm(way)
    turn = np.cross(front / size, way)
    angle = np.arctan2(np.linalg.norm(turn), front @ way / size)
    return Rn.from_rotvec(turn / max(np.linalg.norm(turn), 1e-12) * min(angle, np.radians(limit))).as_matrix()


def radius(found, at, project, scale):
    """radius (m, in the size of the GNM head) of an iris that the portrait shows as the ring `found` = (x, y, radius) at the point `at`; scale: size of the character against GNM"""
    a, b = project(np.stack((at, at + [1e-3, 0, 0])))
    return float(np.clip(RING * found[2] / np.linalg.norm(b - a) * 1e-3 / scale, SMALLEST, LARGEST))
