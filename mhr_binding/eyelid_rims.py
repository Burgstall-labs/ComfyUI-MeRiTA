"""Relax protruding eyelid/lash rims of a bound character (bind POSITION/NORMAL only).

The eyes are found on a grey front render of the geometry itself (baked colour and eye-rim geometry can disagree
by several pixels) with the MediaPipe Face Landmarker (Apache-2.0 code and model). Inside one ellipse per eye the
welded surface gets a bounded neighbour relaxation; skin, UVs, textures and animation stay byte-identical.
"""
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.sparse import coo_matrix

from .arm_weight_blend import _overwrite
from .export import _write_glb
from .glb import read_accessor, read_glb

SIZE = 384
DETECT_UPSCALE = 2
MAX_RETRACTION, ITERATIONS = .004, 80
# MediaPipe face-mesh eye contours; image-left is the subject's right eye
EYE_CONTOURS = ([33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246],
                [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398])


def face_camera_spec(vertices):
    """Orthographic face camera: top 16% of the body, framed at 0.20 x body height."""
    lower, upper = vertices.min(0), vertices.max(0)
    height = upper[1] - lower[1]
    top = vertices[vertices[:, 1] >= upper[1] - .16 * height]
    return {"center": ((top.min(0) + top.max(0)) / 2).tolist(), "scale": float(.20 * height)}


def render_geometry(vertices, faces, normals, spec):
    """Grey camera-lit front render (+Z toward the camera) in the face camera, uint8 RGB."""
    xy = (vertices[:, :2] - np.asarray(spec["center"])[:2]) * (SIZE / spec["scale"])
    screen = np.stack((xy[:, 0] + SIZE / 2 - .5, SIZE / 2 - .5 - xy[:, 1]), 1)
    tri = screen[faces]
    area = (tri[:, 1, 0] - tri[:, 0, 0]) * (tri[:, 2, 1] - tri[:, 0, 1]) - (tri[:, 1, 1] - tri[:, 0, 1]) * (tri[:, 2, 0] - tri[:, 0, 0])
    lo, hi = np.ceil(tri.min(1)).astype(int), np.floor(tri.max(1)).astype(int)
    keep = np.flatnonzero((area < -1e-12) & (hi >= 0).all(1) & (lo < SIZE).all(1) & (hi >= lo).all(1))
    depth = np.full((SIZE, SIZE), -np.inf)
    shade = np.zeros((SIZE, SIZE))
    for f in keep:
        t, z, n = tri[f], vertices[faces[f], 2], normals[faces[f]]
        x0, y0 = np.maximum(lo[f], 0)
        x1, y1 = np.minimum(hi[f], SIZE - 1)
        xs, ys = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1))
        b0 = ((t[1, 0] - xs) * (t[2, 1] - ys) - (t[1, 1] - ys) * (t[2, 0] - xs)) / area[f]
        b1 = ((t[2, 0] - xs) * (t[0, 1] - ys) - (t[2, 1] - ys) * (t[0, 0] - xs)) / area[f]
        bary = np.stack((b0, b1, 1 - b0 - b1), -1)
        d = bary @ z
        visible = (bary >= -1e-6).all(-1) & (d > depth[y0:y1 + 1, x0:x1 + 1])
        if visible.any():
            nn = bary @ n
            lit = .18 + .82 * np.clip(nn[..., 2] / np.maximum(np.linalg.norm(nn, axis=-1), 1e-12), 0, 1)
            depth[y0:y1 + 1, x0:x1 + 1] = np.where(visible, d, depth[y0:y1 + 1, x0:x1 + 1])
            shade[y0:y1 + 1, x0:x1 + 1] = np.where(visible, lit, shade[y0:y1 + 1, x0:x1 + 1])
    srgb = np.where(shade > .0031308, 1.055 * np.power(shade, 1 / 2.4) - .055, 12.92 * shade)
    return np.repeat((np.clip(srgb, 0, 1) * 255 + .5).astype(np.uint8)[..., None], 3, -1)


def detect_eyes(image, model_path):
    """One (cx, cy, rx, ry) ellipse per eye in face-camera pixels, or None with the reason in the report."""
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision

    options = vision.FaceLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(model_path)), num_faces=1)
    big = np.asarray(Image.fromarray(image).resize((SIZE * DETECT_UPSCALE,) * 2, Image.Resampling.LANCZOS))
    with vision.FaceLandmarker.create_from_options(options) as landmarker:
        result = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(big)))
    if not result.face_landmarks:
        return None, {"status": "rejected", "reason": "no face detected"}
    lm = np.array([[p.x * SIZE, p.y * SIZE] for p in result.face_landmarks[0]])
    eyes, report = [], {}
    for name, idx in zip(("image_left", "image_right"), EYE_CONTOURS):
        pts = lm[idx]
        width = float(np.ptp(pts[:, 0]))
        cx, cy = (pts.min(0) + pts.max(0)) / 2
        # MediaPipe's contour sits ~0.12 eye widths lower than the 68-point eyes the relaxation was tuned on
        cy -= .12 * width
        eyes.append((float(cx), float(cy), 1.1 * width, .45 * 1.1 * width))
        report[name] = {"center": [float(cx), float(cy)], "width_px": width}
    (lx, ly, lw, _), (rx, ry, rw, _) = eyes
    checks = {"left_of_right": lx < rx,
              "level": abs(ly - ry) <= .25 * max(lw, rw),
              "similar_size": .6 <= lw / rw <= 1.6,
              "spacing": 1.2 * max(lw, rw) <= rx - lx <= 4.0 * max(lw, rw),
              "inside_frame": all(0 < v < SIZE for e in eyes for v in e[:2])}
    report["checks"] = {k: bool(v) for k, v in checks.items()}
    if not all(checks.values()):
        return None, {**report, "status": "rejected", "reason": "eye landmark checks failed"}
    return eyes, {**report, "status": "accepted", "ellipses_px": [list(e) for e in eyes]}


def smooth_rims_xyz(vertices, faces, camera, eyes, *, max_retraction=.006,
                    strength=1., front_min_z=.015, iterations=80,
                    max_tangential=.0015):
    """Uniform neighbour relaxation in XYZ with fixed exterior and UV welds.

    Unlike an inward-only depth patch this can round an overhanging edge from both sides. Tangential travel
    is limited separately so that a thin eyelid cannot simply shrink away across the eye opening unchecked.
    ``max_retraction`` is the total travel cap, not just inward travel.
    """
    v, f = np.asarray(vertices), np.asarray(faces)
    if v.ndim != 2 or v.shape[1] != 3 or not np.isfinite(v).all():
        raise ValueError('expected finite Nx3 vertices')
    if f.ndim != 2 or f.shape[1] != 3 or f.min() < 0 or f.max() >= len(v):
        raise ValueError('invalid triangle indices')
    if not (0 < max_tangential <= max_retraction <= .01 and 0 < strength <= 1 and 1 <= iterations <= 200):
        raise ValueError('invalid relaxation limits')
    if not eyes or any(len(e) != 4 or e[2] <= 0 or e[3] <= 0 for e in eyes):
        raise ValueError('expected positive-radius eye ellipses')
    if not np.isfinite(camera['scale']) or camera['scale'] <= 0:
        raise ValueError('invalid camera scale')
    original, inverse = np.unique(v, axis=0, return_inverse=True)
    p = original.astype(float)
    xy = (p[:, :2] - np.asarray(camera['center'])[:2]) * (384 / camera['scale'])
    xy[:, 0] += 191.5; xy[:, 1] = 191.5 - xy[:, 1]
    radius = np.stack([np.hypot((xy[:, 0]-x)/rx, (xy[:, 1]-y)/ry) for x,y,rx,ry in eyes]).min(0)
    inside = (radius < 1) & (p[:, 2] > front_min_z)
    ids = np.flatnonzero(inside)
    if not len(ids):
        raise ValueError('empty eye mask')
    wf = inverse[f]; local = wf[inside[wf].any(1)]
    edges = np.unique(np.sort(np.concatenate([local[:,[0,1]],local[:,[1,2]],local[:,[2,0]]]),axis=1),axis=0)
    edges = edges[edges[:,0] != edges[:,1]]
    row, col = np.r_[edges[:,0],edges[:,1]], np.r_[edges[:,1],edges[:,0]]
    adjacency = coo_matrix((np.ones(len(row)),(row,col)),shape=(len(p),len(p))).tocsr()[ids]
    degree = np.asarray(adjacency.sum(1)).ravel()
    if (degree == 0).any():
        raise ValueError('isolated eye vertex')
    t = np.clip((1-radius[ids])/.35,0,1)
    weight = strength*t*t*(3-2*t)
    current = p.copy()
    for _ in range(iterations):
        average = (adjacency @ current) / degree[:,None]
        step = .45 * weight[:,None] * (average-current[ids])
        delta = current[ids] + step - p[ids]
        delta[:,:2] *= np.minimum(1., max_tangential/np.maximum(np.linalg.norm(delta[:,:2],axis=1),1e-30))[:,None]
        delta *= np.minimum(1., max_retraction/np.maximum(np.linalg.norm(delta,axis=1),1e-30))[:,None]
        current[ids] = p[ids] + delta
    result = current.astype(v.dtype)[inverse]
    assert np.array_equal(result[~inside[inverse]],v[~inside[inverse]])
    delta = result.astype(float)-v
    travel = np.linalg.norm(delta,axis=1); changed=travel>0
    return result, {'vertices':len(v),'mask_vertices':int(inside[inverse].sum()),
                    'changed_vertices':int(changed.sum()),'exterior_exact':True,
                    'xy_exact':bool(np.array_equal(result[:,:2],v[:,:2])),
                    'travel_p50_p95_max':np.percentile(travel[changed],[50,95,100]).tolist() if changed.any() else [0.,0.,0.],
                    'max_xy_travel':float(np.linalg.norm(delta[:,:2],axis=1).max()),
                    'units':'normalized BODY units, not millimetres'}


def relax_eyelids(src, dst, model_path):
    """Write `dst` with relaxed eye rims; returns (report, face render). Leaves the mesh unchanged if no eyes are found."""
    document, original = read_glb(src)
    binary = bytearray(original)
    node = [i for i, n in enumerate(document["nodes"]) if "mesh" in n][0]
    prims = document["meshes"][document["nodes"][node]["mesh"]]["primitives"]
    body = max(prims, key=lambda p: document["accessors"][p["attributes"]["POSITION"]]["count"])
    a = body["attributes"]
    V = read_accessor(document, original, a["POSITION"]).astype(np.float64)
    N = read_accessor(document, original, a["NORMAL"]).astype(np.float64)
    F = read_accessor(document, original, body["indices"]).astype(np.int64).reshape(-1, 3)
    spec = face_camera_spec(V)
    image = render_geometry(V, F, N, spec)
    eyes, report = detect_eyes(image, model_path)
    report["camera"] = spec
    if eyes is None:
        _write_glb(Path(dst), document, bytes(binary))
        return report, image
    # Relax in a head-local frame: the smoother expects the face front at z > front_min_z.
    head = V[V[:, 1] >= V[:, 1].max() - .16 * np.ptp(V[:, 1])]
    z0 = head[:, 2].max() - .06  # nose tip ~2-3 cm ahead of the eyes
    spec_local = dict(spec, center=[spec["center"][0], spec["center"][1], spec["center"][2] - z0])
    smoothed, stats = smooth_rims_xyz(V - [0, 0, z0], F, spec_local, eyes, max_retraction=MAX_RETRACTION,
                                      max_tangential=min(.0015, MAX_RETRACTION), iterations=ITERATIONS, front_min_z=0.)
    NV = smoothed + [0, 0, z0]
    changed = np.flatnonzero(np.linalg.norm(NV - V, axis=1) > 0)
    # Area-weighted normals on the welded mesh, written only for faces touching moved vertices.
    _, weld = np.unique(NV, axis=0, return_inverse=True)
    weld = weld.ravel()
    fn = np.cross(NV[F[:, 1]] - NV[F[:, 0]], NV[F[:, 2]] - NV[F[:, 0]])
    acc = np.zeros((weld.max() + 1, 3))
    for c in range(3):
        np.add.at(acc, weld[F[:, c]], fn)
    redo = np.unique(F[np.isin(F, changed).any(1)])
    NN = N.copy()
    NN[redo] = acc[weld[redo]] / np.maximum(np.linalg.norm(acc[weld[redo]], axis=1, keepdims=True), 1e-12)
    st = NV.astype("<f4")
    _overwrite(document, binary, a["POSITION"], st)
    _overwrite(document, binary, a["NORMAL"], NN.astype("<f4"))
    document["accessors"][a["POSITION"]].update(min=st.min(0).tolist(), max=st.max(0).tolist())
    _write_glb(Path(dst), document, bytes(binary))
    report.update(smoothing=stats, moved_vertices=int(len(changed)), normals_rewritten=int(len(redo)))
    return report, image
