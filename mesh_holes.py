"""Holes that the refinement tears into the surface: where the refined mesh lies far behind the coarse one, seen from the front, the back and the sides."""

import numpy as np
from scipy.ndimage import binary_erosion, label

from .mhr_binding.refined_alignment import align_to_reference
from .moving_head.raster import raster

PIXELS = 512  # for the height of the figure
DEEPER = 0.012  # of the height: further behind than this is another surface, not a fold
LEAST = 40  # pixels, about 4 square centimetres on a grown person


def depths(vertices, faces, low, height):
    """How near the surface is in four views (share of the height, -inf where there is nothing)"""
    p = (vertices - low) / height
    for axis, sign in ((2, 1), (2, -1), (0, 1), (0, -1)):
        across, z = p[:, 2 - axis], p[:, axis] * sign
        wide = int(np.ceil((across.max() if len(across) else 1) * PIXELS)) + 4
        xy = np.stack((across, 1 - p[:, 1]), 1) * PIXELS + 2
        yield xy, z, wide


def holes(coarse, refined):
    """Area of the holes in pixels of the four views (see PIXELS). coarse, refined: (vertices, faces) in the same place and scale"""
    low, high = coarse[0].min(0), coarse[0].max(0)
    height, total = high[1] - low[1], 0
    for a, b in zip(depths(*coarse, low, height), depths(*refined, low, height)):
        wide = max(a[2], b[2])
        near = []
        for (xy, z, _), faces in ((a, coarse[1]), (b, refined[1])):
            face, weight = raster(xy[faces], z[faces], wide, PIXELS + 4)
            depth = np.full(face.shape, -np.inf)
            depth[face >= 0] = (z[faces[face[face >= 0]]] * weight[face >= 0]).sum(1)
            near.append(depth)
        with np.errstate(invalid="ignore"):
            open_ = (near[0] > -np.inf) & ~(near[1] > near[0] - DEEPER)
        core, count = label(binary_erosion(open_, iterations=2))  # strands of hair, fingers and edges are narrow
        if count:
            size = np.bincount(core.ravel())[1:]
            total += int(size[size >= LEAST // 4].sum())
    return total


def fewest_holes(coarse, make, seeds):
    """The first refinement without holes, or the one with the fewest. make(seed) -> (mesh, report); -> (mesh, report)"""
    best, found = None, []
    for seed in seeds:
        refined, report = make(seed)
        matrix, _ = align_to_reference(coarse, refined)
        found.append(holes((coarse.vertices, coarse.faces), (refined.vertices @ matrix[:3, :3].T + matrix[:3, 3], refined.faces)))
        if best is None or found[-1] < min(found[:-1]):
            best = refined, {**report, "seed": seed}
        if not found[-1]:
            break
    return best[0], {**best[1], "holes": found}
