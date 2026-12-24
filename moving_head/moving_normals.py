"""Normals for the expressions. A morph target that has only positions leaves the light on the face as it is at rest: Blender works the normals out
anew, but viewers in a browser and game engines do not, and a wide open mouth is then lit as a closed one (up to 35 degrees off)."""

import numpy as np

from .creases import weld
from .glb_edit import Writer, accessor

LEAST = 0.01  # smaller changes (0.6 degrees) are not stored


def turned(points, faces, targets, usual):
    """How much each target (positions relative to points) turns the normals. usual: normals of the resting points, kept where triangles cancel each other out"""
    same = weld(points)
    f = same[faces]
    corner = [np.r_[f[:, k]] for k in range(3)]

    def normals(p):
        a, b, c = (p[k] for k in corner)
        n = np.cross(b - a, c - a)
        out = np.stack([np.bincount(f.ravel(), weights=np.repeat(n[:, k], 3), minlength=len(p)) for k in range(3)], 1)[same]
        length = np.linalg.norm(out, axis=1, keepdims=True)
        return np.where(length > 1e-12, out / np.maximum(length, 1e-12), usual)

    rest = normals(points)
    for t in targets:
        yield (normals(points + t) - rest).astype("f4")


def add_moving_normals(d, b):
    """write them into a GLB document, in place of older ones -> how many targets got some"""
    w, count, zero = Writer(d, b), 0, {}
    read = lambda q, k: accessor(d, b, q["attributes"][k]).astype("f8")
    for mesh in d["meshes"]:
        parts = [q for q in mesh["primitives"] if q.get("targets")]
        if not parts:
            continue
        # over all parts at once, so that the light stays whole where two of them meet
        first = np.cumsum([0] + [d["accessors"][q["attributes"]["POSITION"]]["count"] for q in parts])
        points, usual = [np.concatenate([read(q, k) for q in parts]) for k in ("POSITION", "NORMAL")]
        faces = np.concatenate([accessor(d, b, q["indices"]).reshape(-1, 3).astype(int) + a for q, a in zip(parts, first)])
        targets = (np.concatenate([accessor(d, b, q["targets"][k]["POSITION"]) for q in parts]) for k in range(len(parts[0]["targets"])))
        for k, change in enumerate(turned(points, faces, targets, usual)):
            for q, x in zip(parts, np.split(change, first[1:-1])):
                some = np.flatnonzero(np.abs(x).max(1) > LEAST)
                if not len(some) and len(x) in zero:
                    q["targets"][k] = {**q["targets"][k], "NORMAL": zero[len(x)]}
                    continue
                number = w.sparse(some, x[some], len(x), "VEC3")
                if not len(some):
                    zero[len(x)] = number
                q["targets"][k] = {**q["targets"][k], "NORMAL": number}
                count += len(some) > 0
    return count
