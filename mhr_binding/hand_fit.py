"""Fit the MHR hand to a reconstructed hand and read dense skin rows."""
import numpy as np
import trimesh
from scipy.spatial import cKDTree

from .glb import read_accessor

HAND_NODE_KEY = "merita_mhr_hand"
# MHR skin indices (wrist, elbow).
_SIDES = {"right": (42, 40), "left": (78, 76)}
_SCALE_RANGE = (.9, 1.2)


def _subtree(parents, root):
    out, stack = {root}, [root]
    while stack:
        joint = stack.pop()
        children = [index for index, parent in enumerate(parents) if parent == joint]
        out.update(children)
        stack.extend(children)
    return out


def _similarity(src, dst):
    ms, md = src.mean(0), dst.mean(0)
    x, y = src - ms, dst - md
    u, d, vt = np.linalg.svd(y.T @ x / len(src))
    sign = np.eye(3); sign[2, 2] = np.sign(np.linalg.det(u @ vt))
    rotation = u @ sign @ vt
    scale = float(np.clip(np.trace(np.diag(d) @ sign) / x.var(0).sum(), *_SCALE_RANGE))
    return scale, rotation, md - scale * rotation @ ms


def _fit_hand(src, dst, iterations=40):
    tree = cKDTree(dst)
    scale, rotation, translation = 1., np.eye(3), dst.mean(0) - src.mean(0)
    for _ in range(iterations):
        current = scale * src @ rotation.T + translation
        _, forward = tree.query(current)
        _, backward = cKDTree(current).query(dst)
        scale, rotation, translation = _similarity(np.r_[src, src[backward]], np.r_[dst[forward], dst])
    current = scale * src @ rotation.T + translation
    return scale, rotation, translation, float(np.median(tree.query(current)[0]))


def _local_trs(matrix):
    scale = np.linalg.norm(matrix[:3, :3], axis=0)
    rotation = np.eye(4)
    rotation[:3, :3] = matrix[:3, :3] / scale
    w, x, y, z = trimesh.transformations.quaternion_from_matrix(rotation)
    return matrix[:3, 3].tolist(), [float(x), float(y), float(z), float(w)], scale.tolist()


def _skin_rows(document, binary, attributes, joint_count):
    joints = np.concatenate([read_accessor(document, binary, attributes[key]).astype(np.int64)
                             for key in ("JOINTS_0", "JOINTS_1") if key in attributes], axis=1)
    weights = np.concatenate([read_accessor(document, binary, attributes[key]).astype(np.float64)
                              for key in ("WEIGHTS_0", "WEIGHTS_1") if key in attributes], axis=1)
    dense = np.zeros((len(joints), joint_count))
    np.add.at(dense, (np.repeat(np.arange(len(joints)), joints.shape[1]), joints.ravel()), weights.ravel())
    return dense / dense.sum(1, keepdims=True)
