from dataclasses import dataclass

import numpy as np
import trimesh
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .mesh import GeneratedHumanMesh
from .skinning import SkinnedMeshFrame


NECK = .84  # of the body height


@dataclass
class SimilarityTransform:
    matrix: np.ndarray
    method: str

    def __post_init__(self):
        self.matrix = np.asarray(self.matrix, dtype=np.float64)
        if self.matrix.shape != (4, 4):
            raise ValueError("similarity transform must have shape (4, 4)")

    def apply(self, points):
        points = np.asarray(points, dtype=np.float64)
        homogeneous = np.concatenate((points, np.ones((len(points), 1))), axis=1)
        return (self.matrix @ homogeneous.T).T[:, :3]

    def apply_normals(self, normals):
        if normals is None:
            return None
        matrix = np.linalg.inv(self.matrix[:3, :3]).T
        normals = (matrix @ np.asarray(normals, dtype=np.float64).T).T
        lengths = np.linalg.norm(normals, axis=1, keepdims=True)
        return np.divide(normals, lengths, out=np.zeros_like(normals), where=lengths > 0)


@dataclass
class AlignmentResult:
    vertices: np.ndarray
    normals: np.ndarray | None
    transform: SimilarityTransform
    metrics: dict
    refinement_iterations: int


@dataclass
class SurfaceCorrespondence:
    method: str
    triangle_ids: np.ndarray
    barycentric: np.ndarray
    surface_points: np.ndarray
    surface_normals: np.ndarray
    distances: np.ndarray
    signed_offsets: np.ndarray
    normal_agreement: np.ndarray | None
    joint_indices: np.ndarray
    weights: np.ndarray
    dominant_joints: np.ndarray
    seam_weight_lock: dict | None = None
    hand_constraints: dict | None = None


@dataclass
class CoincidentVertexGroups:
    labels: np.ndarray
    counts: np.ndarray
    tolerance: float

    @property
    def duplicate_group_count(self):
        return int(np.sum(self.counts > 1))

    @property
    def duplicate_vertex_count(self):
        return int(self.counts[self.counts > 1].sum())


def find_coincident_vertex_groups(vertices, tolerance):
    vertices = np.asarray(vertices, dtype=np.float64)
    if vertices.ndim != 2 or vertices.shape[1] != 3:
        raise ValueError("vertices must have shape (N, 3)")
    if tolerance <= 0:
        raise ValueError("coincident vertex tolerance must be positive")
    if not len(vertices):
        return CoincidentVertexGroups(np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64), tolerance)

    pairs = cKDTree(vertices).query_pairs(tolerance, output_type="ndarray")
    if not len(pairs):
        return CoincidentVertexGroups(
            np.arange(len(vertices), dtype=np.int64),
            np.ones(len(vertices), dtype=np.int64),
            tolerance,
        )

    graph = csr_matrix(
        (
            np.ones(len(pairs) * 2, dtype=np.uint8),
            (
                np.concatenate((pairs[:, 0], pairs[:, 1])),
                np.concatenate((pairs[:, 1], pairs[:, 0])),
            ),
        ),
        shape=(len(vertices), len(vertices)),
    )
    _, labels = connected_components(graph, directed=False)
    labels = labels.astype(np.int64, copy=False)
    return CoincidentVertexGroups(labels, np.bincount(labels), tolerance)


def estimate_similarity_transform(source, target, with_scale=True, method="landmarks"):
    source = np.asarray(source, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if source.shape != target.shape or source.ndim != 2 or source.shape[1] != 3 or len(source) < 3:
        raise ValueError("similarity landmarks must be matching arrays with shape (N, 3), N >= 3")

    source_mean = source.mean(0)
    target_mean = target.mean(0)
    source_centered = source - source_mean
    target_centered = target - target_mean
    covariance = target_centered.T @ source_centered / len(source)
    left, singular_values, right = np.linalg.svd(covariance)
    signs = np.ones(3)
    if np.linalg.det(left @ right) < 0:
        signs[-1] = -1
    rotation = left @ np.diag(signs) @ right
    source_variance = np.sum(source_centered * source_centered) / len(source)
    if source_variance <= 0:
        raise ValueError("source landmarks have zero variance")
    scale = float(np.dot(singular_values, signs) / source_variance) if with_scale else 1.0
    translation = target_mean - scale * (rotation @ source_mean)

    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] = scale * rotation
    matrix[:3, 3] = translation
    return SimilarityTransform(matrix, method)


def _height_transform(source, target):
    source_bounds = np.stack((source.min(0), source.max(0)))
    target_bounds = np.stack((target.min(0), target.max(0)))
    source_height = source_bounds[1, 1] - source_bounds[0, 1]
    target_height = target_bounds[1, 1] - target_bounds[0, 1]
    if source_height <= 0 or target_height <= 0:
        raise ValueError("cannot initialize alignment from a zero-height mesh")
    scale = target_height / source_height
    source_center = source_bounds.mean(0)
    target_center = target_bounds.mean(0)
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] *= scale
    matrix[:3, 3] = target_center - scale * source_center
    return SimilarityTransform(matrix, "height_and_center")


def _height_transform_at_yaw(source, target, yaw_degrees):
    angle = np.deg2rad(yaw_degrees)
    cosine = np.cos(angle)
    sine = np.sin(angle)
    yaw = np.eye(4, dtype=np.float64)
    yaw[:3, :3] = (
        (cosine, 0.0, sine),
        (0.0, 1.0, 0.0),
        (-sine, 0.0, cosine),
    )
    rotated = SimilarityTransform(yaw, "yaw").apply(source)
    height = _height_transform(rotated, target)
    method = "height_and_center" if yaw_degrees == 0 else f"height_and_center+yaw_{yaw_degrees:g}"
    return SimilarityTransform(height.matrix @ yaw, method)


def _explicit_orientation_forward_gate(initial: SimilarityTransform, final: SimilarityTransform) -> dict:
    """Reject an ICP result that overturned an explicitly declared facing.

    The third basis vector is the source +Z/front direction after each
    similarity transform.  Scale is intentionally removed before comparing
    directions, so this gate covers semantic yaw drift rather than scale.
    """
    initial_forward = np.asarray(initial.matrix[:3, 2], dtype=np.float64)
    final_forward = np.asarray(final.matrix[:3, 2], dtype=np.float64)
    initial_length = float(np.linalg.norm(initial_forward))
    final_length = float(np.linalg.norm(final_forward))
    if not (np.isfinite(initial_length) and np.isfinite(final_length) and initial_length > 1e-12 and final_length > 1e-12):
        raise ValueError("explicit orientation policy produced a non-finite or degenerate forward direction")
    cosine = float(np.clip(np.dot(initial_forward, final_forward) / (initial_length * final_length), -1.0, 1.0))
    delta_degrees = float(np.degrees(np.arccos(cosine)))
    return {
        "initial_forward": (initial_forward / initial_length).tolist(),
        "final_forward": (final_forward / final_length).tolist(),
        "forward_delta_degrees": delta_degrees,
        "forward_gate_max_degrees": 45.0,
        "forward_gate_passed": bool(delta_degrees <= 45.0 + 1e-9),
    }


def _surface_mesh(mhr_source):
    return trimesh.Trimesh(vertices=mhr_source.posed_vertices, faces=mhr_source.faces, process=False)


def closest_surface_points(mhr_source, points, chunk_size=8192):
    surface = _surface_mesh(mhr_source)
    points = np.asarray(points, dtype=np.float64)
    if not len(points):
        return (
            surface, np.empty((0, 3), dtype=np.float64),
            np.empty(0, dtype=np.float64), np.empty(0, dtype=np.int64),
        )
    closest_chunks = []
    distance_chunks = []
    triangle_chunks = []
    # trimesh constructs candidate-triangle arrays proportional to the query
    # count. Chunking keeps exact triangle proximity while bounding peak RAM
    # for high-resolution generated meshes.
    for start in range(0, len(points), int(chunk_size)):
        stop = min(start + int(chunk_size), len(points))
        closest, distances, triangle_ids = trimesh.proximity.closest_point(
            surface, points[start:stop]
        )
        closest_chunks.append(closest)
        distance_chunks.append(distances)
        triangle_chunks.append(triangle_ids.astype(np.int64, copy=False))
    return (
        surface,
        np.concatenate(closest_chunks),
        np.concatenate(distance_chunks),
        np.concatenate(triangle_chunks),
    )


def _alignment_metrics(distances, body_height):
    scale = body_height if body_height > 0 else 1.0
    return {
        "median_surface_distance": float(np.median(distances)),
        "p90_surface_distance": float(np.percentile(distances, 90)),
        "p95_surface_distance": float(np.percentile(distances, 95)),
        "max_surface_distance": float(distances.max(initial=0.0)),
        "median_over_height": float(np.median(distances) / scale),
        "p90_over_height": float(np.percentile(distances, 90) / scale),
        "p95_over_height": float(np.percentile(distances, 95) / scale),
    }


def _refine_similarity_icp(points, mhr_source, initial, iterations, sample_count, with_scale=True):
    matrix = initial.matrix.copy()
    if len(points) > sample_count:
        indices = np.linspace(0, len(points) - 1, sample_count, dtype=np.int64)
        sampled = points[indices]
    else:
        sampled = points
    previous = np.inf
    completed = 0

    for _ in range(iterations):
        transformed = SimilarityTransform(matrix, initial.method).apply(sampled)
        _, closest, distances, _ = closest_surface_points(mhr_source, transformed)
        cutoff = np.percentile(distances, 90)
        keep = distances <= cutoff
        if keep.sum() < 3:
            break
        delta = estimate_similarity_transform(transformed[keep], closest[keep], with_scale=with_scale, method="similarity_icp")
        matrix = delta.matrix @ matrix
        completed += 1
        current = float(np.median(distances[keep]))
        if abs(previous - current) <= max(mhr_source.height, 1.0) * 1e-6:
            break
        previous = current
    return SimilarityTransform(matrix, f"{initial.method}+similarity_icp"), completed


def turn_to_body(vertices, mhr_source):
    """4x4 matrix that lays a character of the right size along its MHR body. Hair is left out: it is no part of that body"""
    vertices = np.asarray(vertices, dtype=np.float64)
    neck = mhr_source.posed_vertices[:, 1].min() + NECK * mhr_source.height
    start = SimilarityTransform(np.eye(4), "picture")
    return _refine_similarity_icp(vertices[vertices[:, 1] < neck], mhr_source, start, 40, 5000, with_scale=False)[0].matrix


def _alignment_candidate_metrics(points, mhr_source, transform, sample_count):
    if len(points) > sample_count:
        indices = np.linspace(0, len(points) - 1, sample_count, dtype=np.int64)
        points = points[indices]
    transformed = transform.apply(points)
    _, _, distances, _ = closest_surface_points(mhr_source, transformed)
    return _alignment_metrics(distances, mhr_source.height)


def align_generated_mesh_to_mhr(
    mesh: GeneratedHumanMesh,
    mhr_source: SkinnedMeshFrame,
    *,
    generated_landmarks=None,
    mhr_landmarks=None,
    refine_icp=True,
    icp_iterations=8,
    icp_sample_count=5000,
    orientation_policy="auto",
    metrics_sample_count=None,
) -> AlignmentResult:
    """Align a generated mesh to MHR without silently changing semantic facing.

    ``auto`` retains the historical surface-distance choice between 0 and 180
    degrees.  The explicit policies are for sources with a declared semantic
    front convention: Pixal's ``front_positive_z`` maps to the MHR-facing
    zero-degree candidate.  A model transform or paired landmarks is already a
    higher-priority registration authority, so it cannot be combined with an
    explicit yaw policy.
    """
    policy_to_yaw = {
        "front_positive_z": 0.0,
        "yaw_0": 0.0,
        "yaw_180": 180.0,
    }
    valid_policies = {"auto", *policy_to_yaw}
    if orientation_policy not in valid_policies:
        raise ValueError(f"orientation_policy must be one of {sorted(valid_policies)}")
    model_transform = mesh.metadata.get("model_transform")
    has_landmarks = generated_landmarks is not None or mhr_landmarks is not None
    if orientation_policy != "auto" and (model_transform is not None or has_landmarks):
        raise ValueError(
            "explicit orientation_policy conflicts with model_transform or landmark registration"
        )
    if model_transform is not None:
        initials = [(None, SimilarityTransform(np.asarray(model_transform, dtype=np.float64), "model_transform"))]
    elif generated_landmarks is not None or mhr_landmarks is not None:
        if generated_landmarks is None or mhr_landmarks is None:
            raise ValueError("generated and MHR landmarks must be supplied together")
        initials = [(None, estimate_similarity_transform(generated_landmarks, mhr_landmarks, method="body_joints"))]
    else:
        candidate_yaws = (0.0, 180.0) if orientation_policy == "auto" else (policy_to_yaw[orientation_policy],)
        initials = [
            (yaw, _height_transform_at_yaw(mesh.vertices, mhr_source.posed_vertices, yaw))
            for yaw in candidate_yaws
        ]

    candidates = []
    for yaw, initial in initials:
        transform = initial
        refinement_iterations = 0
        if refine_icp:
            transform, refinement_iterations = _refine_similarity_icp(
                mesh.vertices, mhr_source, initial, icp_iterations, icp_sample_count
            )
        candidate_metrics = _alignment_candidate_metrics(
            mesh.vertices, mhr_source, transform, icp_sample_count
        )
        candidates.append((yaw, initial, transform, refinement_iterations, candidate_metrics))

    yaw, initial, transform, refinement_iterations, _ = min(
        candidates,
        key=lambda candidate: (
            candidate[4]["median_surface_distance"],
            candidate[4]["p90_surface_distance"],
            candidate[4]["p95_surface_distance"],
        ),
    )
    orientation_forward_gate = None
    if orientation_policy != "auto":
        orientation_forward_gate = _explicit_orientation_forward_gate(initial, transform)
        if not orientation_forward_gate["forward_gate_passed"]:
            raise ValueError(
                "explicit orientation policy forward gate rejected ICP rotation "
                f"({orientation_forward_gate['forward_delta_degrees']:.3f} degrees)"
            )
    vertices = transform.apply(mesh.vertices)
    normals = transform.apply_normals(mesh.normals)
    measured = vertices[::-(-len(vertices) // metrics_sample_count)] if metrics_sample_count else vertices  # over a minute for all of them
    _, _, distances, _ = closest_surface_points(mhr_source, measured)
    metrics = _alignment_metrics(distances, mhr_source.height)
    metrics["initial_method"] = initial.method
    metrics["final_method"] = transform.method
    metrics["refinement_iterations"] = refinement_iterations
    metrics["orientation_yaw_degrees"] = yaw
    metrics["requested_orientation_policy"] = orientation_policy
    metrics["orientation_selection_basis"] = (
        "surface_distance_auto" if orientation_policy == "auto"
        else f"explicit_policy:{orientation_policy}"
    )
    if orientation_forward_gate is not None:
        metrics["explicit_orientation_forward_gate"] = orientation_forward_gate
    metrics["orientation_candidates"] = [
        {
            "yaw_degrees": candidate_yaw,
            **candidate_metrics,
        }
        for candidate_yaw, _, _, _, candidate_metrics in candidates
    ]
    metrics["transform_matrix"] = transform.matrix.tolist()
    return AlignmentResult(vertices, normals, transform, metrics, refinement_iterations)


def _dense_mhr_weights(mhr_source):
    dense = np.zeros((len(mhr_source.posed_vertices), len(mhr_source.joint_nodes)), dtype=np.float64)
    rows = np.repeat(np.arange(len(dense)), mhr_source.joint_indices.shape[1])
    np.add.at(dense, (rows, mhr_source.joint_indices.reshape(-1)), mhr_source.weights.reshape(-1))
    return dense


def _top_influences(dense, max_influences):
    count = min(max_influences, dense.shape[1])
    indices = np.argpartition(-dense, count - 1, axis=1)[:, :count]
    weights = np.take_along_axis(dense, indices, axis=1)
    order = np.argsort(-weights, axis=1)
    indices = np.take_along_axis(indices, order, axis=1)
    weights = np.take_along_axis(weights, order, axis=1)
    totals = weights.sum(axis=1, keepdims=True)
    if np.any(totals <= 0):
        raise ValueError("weight transfer produced a vertex with no influences")
    weights /= totals
    if count < max_influences:
        indices = np.pad(indices, ((0, 0), (0, max_influences - count)))
        weights = np.pad(weights, ((0, 0), (0, max_influences - count)))
    return indices.astype(np.int64), weights


def _lock_coincident_influences(joint_indices, weights, groups, joint_count):
    duplicate_groups = np.flatnonzero(groups.counts > 1)
    metrics = {
        "tolerance_m": float(groups.tolerance),
        "duplicate_group_count": groups.duplicate_group_count,
        "duplicate_vertex_count": groups.duplicate_vertex_count,
        "corrected_group_count": 0,
        "max_weight_delta_before": 0.0,
    }
    if not len(duplicate_groups):
        return joint_indices, weights, metrics

    first = np.full(len(groups.counts), len(groups.labels), dtype=np.int64)
    np.minimum.at(first, groups.labels, np.arange(len(groups.labels)))
    references = first[groups.labels]
    weight_delta = np.max(np.abs(weights - weights[references]), axis=1)
    joint_difference = np.any(joint_indices != joint_indices[references], axis=1)
    changed = joint_difference | (weight_delta > 1e-12)
    changed_groups = np.unique(groups.labels[changed])
    changed_groups = changed_groups[groups.counts[changed_groups] > 1]
    metrics["corrected_group_count"] = int(len(changed_groups))
    metrics["max_weight_delta_before"] = float(weight_delta.max(initial=0.0))
    if not len(changed_groups):
        return joint_indices, weights, metrics

    order = np.argsort(groups.labels, kind="stable")
    starts = np.concatenate(([0], np.cumsum(groups.counts)))
    influence_count = joint_indices.shape[1]
    for group in changed_groups:
        members = order[starts[group]:starts[group + 1]]
        dense = np.bincount(
            joint_indices[members].reshape(-1),
            weights=weights[members].reshape(-1) / len(members),
            minlength=joint_count,
        )
        count = min(influence_count, joint_count)
        selected = np.argpartition(-dense, count - 1)[:count]
        selected = selected[np.argsort(-dense[selected])]
        selected_weights = dense[selected]
        selected_weights /= selected_weights.sum()
        joint_indices[members] = 0
        weights[members] = 0.0
        joint_indices[members, :count] = selected
        weights[members, :count] = selected_weights
    return joint_indices, weights, metrics


def _topology_motion_weights(vertices, faces, mhr_source, target_frames, dense_mhr):
    candidate_count = min(64, len(mhr_source.posed_vertices))
    candidate_distances, candidates = cKDTree(mhr_source.posed_vertices).query(vertices, k=candidate_count)
    if candidate_count == 1:
        candidate_distances = candidate_distances[:, None]
        candidates = candidates[:, None]

    motion = np.concatenate([
        np.asarray(frame.posed_vertices - mhr_source.posed_vertices, dtype=np.float32)
        for frame in target_frames
    ], axis=1)
    candidate_motion = motion[candidates]

    faces = np.asarray(faces, dtype=np.int64)
    edges = np.vstack((faces[:, (0, 1)], faces[:, (1, 2)], faces[:, (2, 0)]))
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    vertex_count = len(vertices)
    adjacency = csr_matrix(
        (
            np.ones(len(edges) * 2, dtype=np.float32),
            (np.concatenate((edges[:, 0], edges[:, 1])), np.concatenate((edges[:, 1], edges[:, 0]))),
        ),
        shape=(vertex_count, vertex_count),
    )
    degrees = np.asarray(adjacency.sum(axis=1), dtype=np.float32)
    degrees[degrees == 0] = 1.0

    rows = np.arange(vertex_count)
    selected = np.zeros(vertex_count, dtype=np.int64)
    distance_cost = np.asarray(candidate_distances, dtype=np.float32) ** 2
    for _ in range(8):
        neighborhood_motion = candidate_motion[rows, selected]
        for _ in range(32):
            neighborhood_motion = (adjacency @ neighborhood_motion) / degrees
        motion_cost = np.mean((candidate_motion - neighborhood_motion[:, None, :]) ** 2, axis=2)
        selected = np.argmin(distance_cost + 0.5 * motion_cost, axis=1)

    return dense_mhr[candidates[rows, selected]]


def transfer_mhr_skin_weights(
    vertices,
    mhr_source: SkinnedMeshFrame,
    *,
    method="nearest_triangle_barycentric",
    max_influences=8,
    generated_normals=None,
    smoothing_neighbors=6,
    generated_faces=None,
    target_frames=None,
    coincident_vertex_groups=None,
) -> SurfaceCorrespondence:
    if method not in {
        "nearest_vertex",
        "nearest_triangle_barycentric",
        "smoothed_surface_weights",
        "topology_motion_consistent",
    }:
        raise ValueError(f"unknown correspondence method: {method}")
    if not 1 <= max_influences <= 8:
        raise ValueError("max_influences must be between 1 and 8")

    vertices = np.asarray(vertices, dtype=np.float64)
    surface, surface_points, distances, triangle_ids = closest_surface_points(mhr_source, vertices)
    triangles = mhr_source.faces[triangle_ids]
    triangle_vertices = mhr_source.posed_vertices[triangles]
    barycentric = trimesh.triangles.points_to_barycentric(triangle_vertices, surface_points)
    barycentric = np.maximum(barycentric, 0.0)
    barycentric /= barycentric.sum(axis=1, keepdims=True)
    surface_normals = surface.face_normals[triangle_ids]
    offsets = vertices - surface_points
    signed_offsets = np.einsum("ij,ij->i", offsets, surface_normals)
    normal_agreement = None
    if generated_normals is not None:
        normal_agreement = np.einsum("ij,ij->i", np.asarray(generated_normals), surface_normals)

    dense_mhr = _dense_mhr_weights(mhr_source)
    if method == "nearest_vertex":
        _, nearest = cKDTree(mhr_source.posed_vertices).query(vertices, k=1)
        transferred = dense_mhr[nearest]
    elif method == "topology_motion_consistent":
        if generated_faces is None or not target_frames:
            raise ValueError("topology_motion_consistent requires generated faces and animation samples")
        transferred = _topology_motion_weights(vertices, generated_faces, mhr_source, target_frames, dense_mhr)
    else:
        transferred = np.einsum("ni,nij->nj", barycentric, dense_mhr[triangles])
        if method == "smoothed_surface_weights":
            neighbor_count = min(smoothing_neighbors, len(mhr_source.posed_vertices))
            neighbor_distances, neighbors = cKDTree(mhr_source.posed_vertices).query(surface_points, k=neighbor_count)
            if neighbor_count == 1:
                neighbor_distances = neighbor_distances[:, None]
                neighbors = neighbors[:, None]
            factors = 1.0 / np.maximum(neighbor_distances, mhr_source.height * 1e-6)
            factors /= factors.sum(axis=1, keepdims=True)
            smoothed = np.einsum("ni,nij->nj", factors, dense_mhr[neighbors])
            transferred = 0.5 * transferred + 0.5 * smoothed

    joint_indices, weights = _top_influences(transferred, max_influences)
    if coincident_vertex_groups is None:
        tolerance = max(mhr_source.height, 1.0) * 1e-6
        coincident_vertex_groups = find_coincident_vertex_groups(vertices, tolerance)
    joint_indices, weights, seam_weight_lock = _lock_coincident_influences(
        joint_indices,
        weights,
        coincident_vertex_groups,
        len(mhr_source.joint_nodes),
    )
    dominant_joints = joint_indices[:, 0]
    return SurfaceCorrespondence(
        method=method,
        triangle_ids=triangle_ids,
        barycentric=barycentric,
        surface_points=surface_points,
        surface_normals=surface_normals,
        distances=distances,
        signed_offsets=signed_offsets,
        normal_agreement=normal_agreement,
        joint_indices=joint_indices,
        weights=weights,
        dominant_joints=dominant_joints,
        seam_weight_lock=seam_weight_lock,
    )


def correspondence_metrics(correspondence: SurfaceCorrespondence, body_height):
    distances = correspondence.distances
    metrics = _alignment_metrics(distances, body_height)
    limits = (("body_tight", 0.02), ("normal_clothing", 0.05), ("loose_clothing_hair", 0.10))
    previous = 0.0
    groups = {}
    for name, limit in limits:
        mask = (distances >= previous) & (distances < limit)
        groups[name] = {"count": int(mask.sum()), "fraction": float(mask.mean())}
        previous = limit
    mask = distances >= previous
    groups["strongly_non_body"] = {"count": int(mask.sum()), "fraction": float(mask.mean())}
    metrics["distance_groups_m"] = groups
    if correspondence.normal_agreement is not None:
        metrics["normal_agreement_median"] = float(np.median(correspondence.normal_agreement))
        metrics["normal_disagreement_fraction"] = float(np.mean(correspondence.normal_agreement < 0.25))
    metrics["seam_weight_lock"] = correspondence.seam_weight_lock or {}
    metrics["hand_constraints"] = correspondence.hand_constraints or {}
    return metrics
