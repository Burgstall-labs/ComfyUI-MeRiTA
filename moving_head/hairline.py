"""The rim of the photographed hair: loose crumbs of generated hair go, hair that stands off the skin takes no skin colour."""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

SMALL = 4.0e-4  # m2, a piece of hair on its own that is smaller than this is a crumb of the generated hair
LIES, STANDS = 1.0e-3, 3.0e-3  # m above the skin
BESIDE = 4.5e-3  # m, skin this near to the hair goes under its edge
CHIP = 0.5e-4  # m2
sm = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))


def crumbs(points, quads, share, small=SMALL):
    """Number of the small piece each point of the hair body belongs to, or -1. Such a piece hangs together with the rest only through its thin rim. share: 1 for real hair, 0 for the rim under the skin"""
    out = np.full(len(points), -1)
    q = quads[(share > 0.7)[quads].all(1)]
    if not len(q):
        return out
    e = np.concatenate([q[:, [k, (k + 1) % 4]] for k in range(4)])
    n, piece = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(points),) * 2), directed=False)
    area = np.linalg.norm(np.cross(points[q[:, 2]] - points[q[:, 0]], points[q[:, 3]] - points[q[:, 1]]), axis=1) / 2
    area = np.bincount(piece[q[:, 0]], weights=area, minlength=n)
    area[area.argmax()] = 0
    out[q] = np.where((area > 0) & (area < small), np.arange(n), -1)[piece[q]]
    return out


def around(points, crumb, rest, reach=6e-3):
    """The crumb and its own rim: the points that lie within reach of the crumb and nearer to it than to the rest of the hair"""
    d = cKDTree(crumb).query(points, distance_upper_bound=reach, workers=8)[0]
    return np.isfinite(d) & (d < cKDTree(rest).query(points, workers=8)[0])


def skin_shines_through(height):
    """1 for hair that lies on the skin: past its photographed edge it shows the photographed skin. 0 for a lock that stands off: that stays hair to its end"""
    return 1 - sm((height - LIES) / (STANDS - LIES))


def photo_share(mm):
    """How much of the photograph the skin takes at this distance (mm) from the photographed hair"""
    return (1 - sm((mm - 2.0) / 2.5)).astype("f4")


def before_face(points, face, normals, near=2.5e-3, far=20e-3, beside=4e-3):
    """Points that stand clear of the new face, before it and not only beside its edge (m)"""
    if not len(face):
        return np.zeros(len(points), bool)
    way = points - face[(j := cKDTree(face).query(points, workers=8)[1])]
    height = (way * normals[j]).sum(1)
    return (height > near) & (height < far) & (np.linalg.norm(way - height[:, None] * normals[j], axis=1) < beside)


def loose(points, faces, kept, small=SMALL):
    """Triangles that hang on nothing after a cut: they are in a small piece now and were in a larger one before. Points at the same place are one point, whatever part they belong to"""
    same = np.unique((points * 1e5).round().astype("i8"), axis=0, return_inverse=True)[1].ravel()[faces]
    size = np.linalg.norm(np.cross(points[faces[:, 1]] - points[faces[:, 0]], points[faces[:, 2]] - points[faces[:, 0]]), axis=1) / 2

    def piece_area(use):
        e = np.r_[same[use][:, :2], same[use][:, 1:]]
        n, piece = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(same.max() + 1,) * 2), directed=False)
        of = piece[same[:, 0]]
        return np.bincount(of[use], weights=size[use], minlength=n)[of]

    return kept & (piece_area(kept) < small) & (piece_area(np.ones(len(faces), bool)) >= small)


def press_beside(up, distance, share):
    """How far the skin beside the hair moves inwards (m). Its large triangles cross the edge of the hair body nearly parallel and would end in a zigzag. up: height over the hair, share: 1 for real hair"""
    return np.where((distance < BESIDE) & (share > 0.7) & (up < STANDS), np.maximum(up + 0.8e-3, 0), 0)


def chips(points, quads, height, small=CHIP):
    """Points of a surface (quads or triangles) that come through another one in a small spot of their own. height: over the other surface, inf beside it"""
    out = np.zeros(len(points), bool)
    q = quads[(height > 0)[quads].any(1)]
    if not len(q):
        return out
    n = q.shape[1]
    e = np.concatenate([q[:, [k, (k + 1) % n]] for k in range(n)])
    n, piece = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(points),) * 2), directed=False)
    area = sum(np.linalg.norm(np.cross(points[q[:, k]] - points[q[:, 0]], points[q[:, k + 1]] - points[q[:, 0]]), axis=1) for k in range(1, q.shape[1] - 1)) / 2
    area = np.bincount(piece[q[:, 0]], weights=area, minlength=n)
    out[q] = (area[piece[q[:, 0]]] < small)[:, None]
    return out & (height > 0) & np.isfinite(height)


def rooted(shows_skin):
    """Share of strands that grow on each quad: a strand has the colour of its root, so none where the hair body shows skin. shows_skin: (quads, 4)"""
    return 1 - sm(shows_skin.max(1) / 0.3)


def ragged(faces, cut, behind):
    """Triangles left at the edge of a cut whose corners all have the hair body behind them (behind: per point)"""
    edge = np.zeros(len(behind), bool)
    edge[faces[cut]] = True
    return ~cut & edge[faces].any(1) & behind[faces].all(1)


def sink(height):
    """How far hair goes inwards that lies level with the face (m): its large quads would come through between their corners"""
    return np.where((height > -1.0e-3) & (height < 0.3e-3), height + 1.5e-3, 0)


def under_face(points, quads, face, out):
    """Small spots of the hair body that come through the face (points and normals) go 2 mm under it; -> the points, which of them moved"""
    j = cKDTree(face).query(points, workers=8)[1]
    way = points - face[j]
    up = (way * out[j]).sum(1)
    over = (np.linalg.norm(way - up[:, None] * out[j], axis=1) < 0.004) & (np.abs(up) < 0.006)
    spot = chips(points, quads, np.where(over, up, np.inf))
    return points - out[j] * (np.where(spot, up + 0.002, 0))[:, None], spot


def turns_back(paths):
    """Strands that go to and fro instead of along the hair, as in a narrow crease of the hair body, where they stand out as a tuft. paths: strands x points x 3"""
    length = np.linalg.norm(np.diff(paths, axis=1), axis=2).sum(1)
    return np.linalg.norm(paths[:, -1] - paths[:, 0], axis=1) < 0.75 * length
