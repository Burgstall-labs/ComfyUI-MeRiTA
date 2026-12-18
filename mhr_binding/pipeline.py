from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np

from .correspondence import (
    AlignmentResult,
    SurfaceCorrespondence,
    align_generated_mesh_to_mhr,
    correspondence_metrics,
    find_coincident_vertex_groups,
    transfer_mhr_skin_weights,
)
from .export import build_animated_glb
from .mesh import GeneratedHumanMesh
from .refinement import (
    apply_hand_constraints,
    refine_texture_gutters,
    refine_unstable_weights,
    resolve_refinement_settings,
)
from .skinning import (
    SkinnedMeshFrame,
    animation_range,
    blend_skin_matrices,
    forward_skin,
    inverse_skin,
    load_skinned_mesh_frame,
    reconstruction_metrics,
)
from .validation import validate_bound_glb, validate_texture_preservation


CORRESPONDENCE_METHODS = (
    "nearest_vertex",
    "nearest_triangle_barycentric",
    "smoothed_surface_weights",
    "topology_motion_consistent",
)


def _binding_progress(started: float, message: str) -> None:
    """Make long CPU binding phases observable without changing its receipt."""
    print(f"[MeRiTA bind +{perf_counter() - started:.1f}s] {message}", flush=True)


@dataclass
class MethodResult:
    correspondence: SurfaceCorrespondence
    rest_vertices: np.ndarray
    metrics: dict


@dataclass
class BindingResult:
    mesh: GeneratedHumanMesh
    alignment: AlignmentResult
    method_results: dict[str, MethodResult]
    best_method: str
    output_path: Path | None
    metrics: dict


def verify_mhr_compatibility(source: SkinnedMeshFrame, animated: SkinnedMeshFrame):
    if len(source.joint_nodes) != len(animated.joint_nodes):
        raise ValueError("source and animated MHR skins have different joint counts")
    source_names = [source.document["nodes"][int(index)].get("name") for index in source.joint_nodes]
    animated_names = [animated.document["nodes"][int(index)].get("name") for index in animated.joint_nodes]
    if source_names != animated_names:
        raise ValueError("source and animated MHR skins use different joint ordering")
    if source.inverse_bind_matrices.shape != animated.inverse_bind_matrices.shape or not np.allclose(
        source.inverse_bind_matrices, animated.inverse_bind_matrices, atol=1e-5
    ):
        raise ValueError("source and animated MHR skins use different inverse bind matrices")
    if source.rest_vertices.shape != animated.rest_vertices.shape or source.faces.shape != animated.faces.shape:
        raise ValueError("source and animated MHR meshes use different topology")
    if not np.array_equal(source.faces, animated.faces):
        raise ValueError("source and animated MHR face indices differ")


def _surface_relative_rest(vertices, correspondence, source_matrices):
    blended = blend_skin_matrices(correspondence.joint_indices, correspondence.weights, source_matrices)
    inverse = np.linalg.inv(blended)
    surface_h = np.concatenate((correspondence.surface_points, np.ones((len(vertices), 1))), axis=1)
    rest_surface = np.einsum("nij,nj->ni", inverse, surface_h)[:, :3]
    offset = np.asarray(vertices) - correspondence.surface_points
    left, _, right = np.linalg.svd(blended[:, :3, :3])
    rotation = left @ right
    reflected = np.linalg.det(rotation) < 0
    if np.any(reflected):
        left[reflected, :, -1] *= -1
        rotation[reflected] = left[reflected] @ right[reflected]
    rest_offset = np.einsum("nji,nj->ni", rotation, offset)
    return rest_surface + rest_offset


def _motion_agreement(
    source_vertices,
    rest_vertices,
    correspondence,
    source_mhr,
    target_frames,
):
    close_mask = correspondence.distances < 0.02
    threshold = 0.02
    if close_mask.sum() < min(100, len(close_mask)):
        close_mask = correspondence.distances < 0.05
        threshold = 0.05
    if not np.any(close_mask):
        close_mask = np.ones(len(close_mask), dtype=bool)
        threshold = None

    all_errors = []
    frames = []
    max_displacement_over_height = 0.0
    nonfinite_vertices = 0
    source_surface = correspondence.surface_points
    triangle_vertices = source_mhr.faces[correspondence.triangle_ids]

    for target in target_frames:
        posed = forward_skin(
            rest_vertices,
            correspondence.joint_indices,
            correspondence.weights,
            target.joint_skin_matrices_world,
        )
        target_surface = np.einsum(
            "ni,nij->nj",
            correspondence.barycentric,
            target.posed_vertices[triangle_vertices],
        )
        object_motion = posed - source_vertices
        surface_motion = target_surface - source_surface
        errors = np.linalg.norm(object_motion - surface_motion, axis=1)
        selected = errors[close_mask]
        all_errors.append(selected)
        displacement = np.linalg.norm(object_motion, axis=1)
        max_displacement_over_height = max(
            max_displacement_over_height,
            float(displacement.max(initial=0.0) / max(source_mhr.height, 1e-12)),
        )
        nonfinite_vertices += int((~np.isfinite(posed)).any(axis=1).sum())
        frames.append({
            "time": target.time,
            "median": float(np.median(selected)),
            "p95": float(np.percentile(selected, 95)),
            "max": float(selected.max(initial=0.0)),
        })

    errors = np.concatenate(all_errors) if all_errors else np.zeros(1)
    return {
        "close_surface_threshold_m": threshold,
        "evaluated_vertex_count": int(close_mask.sum()),
        "median": float(np.median(errors)),
        "p95": float(np.percentile(errors, 95)),
        "max": float(errors.max(initial=0.0)),
        "median_over_height": float(np.median(errors) / max(source_mhr.height, 1e-12)),
        "p95_over_height": float(np.percentile(errors, 95) / max(source_mhr.height, 1e-12)),
        "max_displacement_over_height": max_displacement_over_height,
        "nonfinite_vertices": nonfinite_vertices,
        "exploding": bool(nonfinite_vertices or max_displacement_over_height > 3.0),
        "frames": frames,
    }


def _deformation_metrics(
    source_vertices,
    rest_vertices,
    joint_indices,
    weights,
    target_frames,
    faces,
    body_height,
    coincident_groups,
):
    edges = np.vstack((faces[:, (0, 1)], faces[:, (1, 2)], faces[:, (2, 0)]))
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    source_lengths = np.linalg.norm(source_vertices[edges[:, 0]] - source_vertices[edges[:, 1]], axis=1)
    denominator = np.maximum(source_lengths, max(body_height, 1.0) * 1e-8)
    source_cross = np.cross(
        source_vertices[faces[:, 1]] - source_vertices[faces[:, 0]],
        source_vertices[faces[:, 2]] - source_vertices[faces[:, 0]],
    )
    source_area = np.linalg.norm(source_cross, axis=1)
    valid_faces = source_area > max(body_height, 1.0) ** 2 * 1e-12
    ratios = []
    area_ratios = []
    flip_events = 0
    edge_frames = []
    triangle_frames = []

    duplicate_groups = coincident_groups.counts > 1
    seam_openings = []
    seam_frames = []
    first = np.full(len(coincident_groups.counts), len(source_vertices), dtype=np.int64)
    np.minimum.at(first, coincident_groups.labels, np.arange(len(source_vertices)))
    references = first[coincident_groups.labels]
    source_gaps = np.linalg.norm(source_vertices - source_vertices[references], axis=1)
    for target in target_frames:
        posed = forward_skin(rest_vertices, joint_indices, weights, target.joint_skin_matrices_world)
        lengths = np.linalg.norm(posed[edges[:, 0]] - posed[edges[:, 1]], axis=1)
        frame_ratios = lengths / denominator
        ratios.append(frame_ratios)
        edge_frames.append({
            "time": target.time,
            "p99_ratio": float(np.percentile(frame_ratios, 99)),
            "p99_9_ratio": float(np.percentile(frame_ratios, 99.9)),
            "max_ratio": float(frame_ratios.max(initial=0.0)),
            "edges_over_5x": int(np.sum(frame_ratios > 5.0)),
            "max_edge_length": float(lengths.max(initial=0.0)),
        })

        posed_gaps = np.linalg.norm(posed - posed[references], axis=1)

        posed_cross = np.cross(
            posed[faces[:, 1]] - posed[faces[:, 0]],
            posed[faces[:, 2]] - posed[faces[:, 0]],
        )
        frame_area_ratios = np.ones(len(faces), dtype=np.float64)
        frame_area_ratios[valid_faces] = np.linalg.norm(posed_cross[valid_faces], axis=1) / source_area[valid_faces]
        selected_area_ratios = frame_area_ratios[valid_faces]
        expected_cross = np.zeros_like(source_cross)
        for corner in range(3):
            expected_cross += np.einsum(
                "nij,nj->ni",
                target.joint_skin_matrices_world[joint_indices[faces[:, corner], 0], :3, :3],
                source_cross,
            )
        flipped = valid_faces & (np.einsum("ij,ij->i", expected_cross, posed_cross) < 0.0)
        flip_events += int(flipped.sum())
        area_ratios.append(selected_area_ratios)
        opening = np.maximum(posed_gaps - source_gaps, 0.0)
        triangle_frames.append({
            "time": target.time,
            "p01_area_ratio": float(np.percentile(selected_area_ratios, 1)) if len(selected_area_ratios) else 1.0,
            "min_area_ratio": float(selected_area_ratios.min(initial=1.0)),
            "triangles_under_0_2x": int(np.sum(selected_area_ratios < 0.2)),
            "triangles_under_0_35x": int(np.sum(selected_area_ratios < 0.35)),
            "flipped_triangles": int(flipped.sum()),
        })
        group_opening = np.zeros(len(coincident_groups.counts), dtype=np.float64)
        np.maximum.at(group_opening, coincident_groups.labels, opening)
        values = group_opening[duplicate_groups]
        seam_openings.append(values)
        seam_frames.append({
            "time": target.time,
            "p95_opening_m": float(np.percentile(values, 95)) if len(values) else 0.0,
            "max_opening_m": float(values.max(initial=0.0)),
            "groups_over_1mm": int(np.sum(values > 0.001)),
            "groups_over_5mm": int(np.sum(values > 0.005)),
        })
    combined = np.concatenate(ratios) if ratios else np.ones(1)
    edge_metrics = {
        "edge_count": len(edges),
        "p99_ratio": float(np.percentile(combined, 99)),
        "p99_9_ratio": float(np.percentile(combined, 99.9)),
        "max_ratio": float(combined.max(initial=0.0)),
        "edges_over_2x": int(np.sum(combined > 2.0)),
        "edges_over_5x": int(np.sum(combined > 5.0)),
        "frames": edge_frames,
    }
    combined_area = np.concatenate(area_ratios) if area_ratios else np.ones(1)
    triangle_metrics = {
        "triangle_count": int(valid_faces.sum()),
        "p01_area_ratio": float(np.percentile(combined_area, 1)),
        "min_area_ratio": float(combined_area.min(initial=1.0)),
        "triangles_under_0_2x": int(np.sum(combined_area < 0.2)),
        "triangles_under_0_35x": int(np.sum(combined_area < 0.35)),
        "flipped_triangle_events": flip_events,
        "frames": triangle_frames,
    }
    combined_opening = (
        np.concatenate(seam_openings)
        if coincident_groups.duplicate_group_count and seam_openings
        else np.zeros(1)
    )
    scale = max(body_height, 1e-12)
    seam_metrics = {
        "tolerance_m": float(coincident_groups.tolerance),
        "duplicate_group_count": coincident_groups.duplicate_group_count,
        "duplicate_vertex_count": coincident_groups.duplicate_vertex_count,
        "source_max_gap_m": float(source_gaps.max(initial=0.0)),
        "p95_opening_m": float(np.percentile(combined_opening, 95)),
        "max_opening_m": float(combined_opening.max(initial=0.0)),
        "p95_opening_over_height": float(np.percentile(combined_opening, 95) / scale),
        "max_opening_over_height": float(combined_opening.max(initial=0.0) / scale),
        "max_groups_over_1mm": max((frame["groups_over_1mm"] for frame in seam_frames), default=0),
        "max_groups_over_5mm": max((frame["groups_over_5mm"] for frame in seam_frames), default=0),
        "frames": seam_frames,
    }
    return edge_metrics, triangle_metrics, seam_metrics


def _sample_animation_frames(path, animation_index, sample_count):
    first = load_skinned_mesh_frame(path, animation_index=animation_index, time=0.0)
    start, end = animation_range(first.document, first.binary, animation_index)
    times = np.linspace(start, end, sample_count)
    return [
        load_skinned_mesh_frame(path, animation_index=animation_index, time=float(time))
        for time in times
    ]


def _evaluate_correspondence(
    alignment,
    correspondence,
    source_mhr,
    target_frames,
    faces,
    coincident_groups,
    roundtrip_gate,
):
    rest_vertices, condition = inverse_skin(
        alignment.vertices,
        correspondence.joint_indices,
        correspondence.weights,
        source_mhr.joint_skin_matrices_world,
    )
    reconstructed = forward_skin(
        rest_vertices,
        correspondence.joint_indices,
        correspondence.weights,
        source_mhr.joint_skin_matrices_world,
    )
    roundtrip = reconstruction_metrics(alignment.vertices, reconstructed, source_mhr.height)
    surface_relative = _surface_relative_rest(
        alignment.vertices, correspondence, source_mhr.joint_skin_matrices_world
    )
    surface_reconstructed = forward_skin(
        surface_relative,
        correspondence.joint_indices,
        correspondence.weights,
        source_mhr.joint_skin_matrices_world,
    )
    surface_roundtrip = reconstruction_metrics(alignment.vertices, surface_reconstructed, source_mhr.height)
    motion = _motion_agreement(
        alignment.vertices, rest_vertices, correspondence, source_mhr, target_frames
    )
    edge_deformation, triangle_deformation, seam_continuity = _deformation_metrics(
        alignment.vertices,
        rest_vertices,
        correspondence.joint_indices,
        correspondence.weights,
        target_frames,
        faces,
        source_mhr.height,
        coincident_groups,
    )
    metrics = {
        "correspondence": correspondence_metrics(correspondence, source_mhr.height),
        "roundtrip": roundtrip,
        "surface_relative_offset_roundtrip": surface_roundtrip,
        "surface_relative_offset_gate_passed": surface_roundtrip["p95_over_height"] <= roundtrip_gate,
        "motion_agreement": motion,
        "edge_deformation": edge_deformation,
        "triangle_deformation": triangle_deformation,
        "seam_continuity": seam_continuity,
        "matrix_condition": {
            "median": float(np.median(condition)),
            "max": float(condition.max(initial=0.0)),
        },
        "roundtrip_gate_passed": roundtrip["p95_over_height"] <= roundtrip_gate,
    }
    return MethodResult(correspondence, rest_vertices, metrics)


def _weight_difference_count(left, right, joint_count):
    dense_left = np.zeros((len(left.weights), joint_count), dtype=np.float64)
    dense_right = np.zeros_like(dense_left)
    rows = np.repeat(np.arange(len(dense_left)), left.weights.shape[1])
    np.add.at(dense_left, (rows, left.joint_indices.reshape(-1)), left.weights.reshape(-1))
    np.add.at(dense_right, (rows, right.joint_indices.reshape(-1)), right.weights.reshape(-1))
    return int(np.sum(np.max(np.abs(dense_left - dense_right), axis=1) > 1e-8))


def _metric_snapshot(result):
    metrics = result.metrics
    return {
        "correspondence_p95_m": metrics["correspondence"]["p95_surface_distance"],
        "roundtrip_p95_over_height": metrics["roundtrip"]["p95_over_height"],
        "motion_p95_over_height": metrics["motion_agreement"]["p95_over_height"],
        "edge_p99_9_ratio": metrics["edge_deformation"]["p99_9_ratio"],
        "triangles_under_0_2x": metrics["triangle_deformation"]["triangles_under_0_2x"],
        "flipped_triangle_events": metrics["triangle_deformation"]["flipped_triangle_events"],
        "seam_max_opening_m": metrics["seam_continuity"]["max_opening_m"],
    }


def _candidate_decision(baseline, candidate, affected_vertex_count, safe_auto, roundtrip_gate):
    baseline_metrics = _metric_snapshot(baseline)
    candidate_metrics = _metric_snapshot(candidate)
    material_tolerance = 0.02
    collapse_tolerance = int(np.ceil(baseline_metrics["triangles_under_0_2x"] * material_tolerance))
    flip_tolerance = int(np.ceil(baseline_metrics["flipped_triangle_events"] * material_tolerance))
    improvements = {
        "edge_stretch": candidate_metrics["edge_p99_9_ratio"] < baseline_metrics["edge_p99_9_ratio"] - 1e-8,
        "triangle_collapse": candidate_metrics["triangles_under_0_2x"] < baseline_metrics["triangles_under_0_2x"],
        "triangle_flips": candidate_metrics["flipped_triangle_events"] < baseline_metrics["flipped_triangle_events"],
    }
    gates = {
        "correspondence_not_worse": candidate_metrics["correspondence_p95_m"] <= baseline_metrics["correspondence_p95_m"] + 1e-12,
        "roundtrip_not_worse": (
            candidate_metrics["roundtrip_p95_over_height"] <= roundtrip_gate
            and candidate_metrics["roundtrip_p95_over_height"] <= baseline_metrics["roundtrip_p95_over_height"] + 1e-12
        ),
        "motion_not_materially_worse": candidate_metrics["motion_p95_over_height"] <= baseline_metrics["motion_p95_over_height"] * (1.0 + material_tolerance) + 1e-8,
        "edge_stretch_not_materially_worse": candidate_metrics["edge_p99_9_ratio"] <= baseline_metrics["edge_p99_9_ratio"] * (1.0 + material_tolerance) + 1e-6,
        "triangle_collapse_not_materially_worse": candidate_metrics["triangles_under_0_2x"] <= baseline_metrics["triangles_under_0_2x"] + collapse_tolerance,
        "triangle_flips_not_materially_worse": candidate_metrics["flipped_triangle_events"] <= baseline_metrics["flipped_triangle_events"] + flip_tolerance,
        "seam_continuity_not_worse": candidate_metrics["seam_max_opening_m"] <= baseline_metrics["seam_max_opening_m"] + 1e-9,
        "motion_sanity": not candidate.metrics["motion_agreement"]["exploding"],
    }
    improved = any(improvements.values())
    strict_gates = (
        "correspondence_not_worse",
        "roundtrip_not_worse",
        "seam_continuity_not_worse",
        "motion_sanity",
    )
    required_gates = tuple(gates) if safe_auto else strict_gates
    gates_passed = all(gates[name] for name in required_gates)
    accepted = bool(affected_vertex_count and gates_passed and (improved or not safe_auto))
    if not affected_vertex_count:
        reason = "no skin weights changed"
    elif not gates_passed:
        reason = "candidate worsened a protected metric"
    elif safe_auto and not improved:
        reason = "candidate did not improve deformation metrics"
    else:
        reason = "candidate passed refinement gates"
    return {
        "accepted": accepted,
        "reason": reason,
        "safe_auto_gating": bool(safe_auto),
        "required_gates": list(required_gates),
        "material_deformation_tolerance": material_tolerance,
        "affected_vertex_count": int(affected_vertex_count),
        "improvements": improvements,
        "gates": gates,
        "baseline_metrics": baseline_metrics,
        "candidate_metrics": candidate_metrics,
        "glb_validity_evaluated": False,
    }



def bind_generated_mesh(
    mesh: GeneratedHumanMesh,
    source_mhr: SkinnedMeshFrame,
    animated_mhr_path: str | Path,
    *,
    output_path: str | Path | None = None,
    animated_animation_index=0,
    methods=CORRESPONDENCE_METHODS,
    max_influences=8,
    refine_icp=True,
    motion_sample_count=7,
    roundtrip_gate=1e-6,
    keep_mhr_debug=False,
    double_sided_materials=False,
    refinement_preset="safe_auto",
    uv_gutter="preset",
    hand_constraints="preset",
    weight_refinement="preset",
    hand_vertex_mask=None,
    orientation_policy="auto",
    cancel_check=None,
) -> BindingResult:
    if cancel_check is not None and not callable(cancel_check):
        raise TypeError("cancel_check must be callable")
    started = perf_counter()

    def progress(message):
        # The caller owns cancellation; this CPU library never imports Comfy.
        if cancel_check is not None:
            cancel_check()
        _binding_progress(started, message)

    progress("starting CPU binding setup and texture-gutter refinement")
    refinement = resolve_refinement_settings(
        refinement_preset,
        uv_gutter=uv_gutter,
        hand_constraints=hand_constraints,
        weight_refinement=weight_refinement,
    )
    texture_refinement = refine_texture_gutters(mesh, refinement["resolved"]["uv_gutter_px"])
    progress("loading animated MHR reference and checking compatibility")
    animated_reference = load_skinned_mesh_frame(
        animated_mhr_path, animation_index=animated_animation_index, time=0.0
    )
    verify_mhr_compatibility(source_mhr, animated_reference)
    progress("aligning generated mesh to MHR rest surface")
    alignment = align_generated_mesh_to_mhr(
        mesh, source_mhr, refine_icp=refine_icp, orientation_policy=orientation_policy,
    )
    progress(f"sampling {motion_sample_count} motion frames and finding seam groups")
    target_frames = _sample_animation_frames(animated_mhr_path, animated_animation_index, motion_sample_count)
    seam_tolerance = max(source_mhr.height, 1.0) * 1e-6
    coincident_groups = find_coincident_vertex_groups(alignment.vertices, seam_tolerance)
    method_results = {}

    for method in methods:
        progress(f"correspondence {method}: transferring weights and evaluating motion")
        correspondence = transfer_mhr_skin_weights(
            alignment.vertices,
            source_mhr,
            method=method,
            max_influences=max_influences,
            generated_normals=alignment.normals,
            generated_faces=mesh.faces,
            target_frames=target_frames,
            coincident_vertex_groups=coincident_groups,
        )
        method_results[method] = _evaluate_correspondence(
            alignment,
            correspondence,
            source_mhr,
            target_frames,
            mesh.faces,
            coincident_groups,
            roundtrip_gate,
        )
        progress(f"correspondence {method}: evaluation complete")

    eligible = [
        method for method, result in method_results.items()
        if result.metrics["roundtrip_gate_passed"] and not result.metrics["motion_agreement"]["exploding"]
    ]
    if not eligible:
        raise ValueError("no correspondence method passed the inverse-skin round-trip and motion sanity gates")
    best_method = min(
        eligible,
        key=lambda method: (
            method_results[method].metrics["seam_continuity"]["max_opening_over_height"],
            method_results[method].metrics["edge_deformation"]["p99_9_ratio"],
            method_results[method].metrics["motion_agreement"]["p95_over_height"],
        ),
    )
    best = method_results[best_method]
    progress(f"selected {best_method}; applying guarded hand and weight refinement")

    baseline = best
    candidate_correspondence = baseline.correspondence
    if refinement["resolved"]["hand_constraints"]:
        candidate_correspondence, hand_report = apply_hand_constraints(
            candidate_correspondence,
            alignment.vertices,
            source_mhr,
            hand_vertex_mask,
            coincident_groups,
            max_influences,
        )
    else:
        hand_report = {"status": "off", "affected_vertex_count": 0}

    candidate_rest, _ = inverse_skin(
        alignment.vertices,
        candidate_correspondence.joint_indices,
        candidate_correspondence.weights,
        source_mhr.joint_skin_matrices_world,
    )
    candidate_correspondence, weight_report = refine_unstable_weights(
        candidate_correspondence,
        alignment.vertices,
        candidate_rest,
        target_frames,
        mesh.faces,
        source_mhr,
        coincident_groups,
        refinement["resolved"]["weight_refinement"],
        max_influences,
    )
    progress("evaluating refined correspondence and acceptance gates")
    candidate = _evaluate_correspondence(
        alignment,
        candidate_correspondence,
        source_mhr,
        target_frames,
        mesh.faces,
        coincident_groups,
        roundtrip_gate,
    )
    affected_vertex_count = _weight_difference_count(
        baseline.correspondence,
        candidate.correspondence,
        len(source_mhr.joint_nodes),
    )
    decision = _candidate_decision(
        baseline,
        candidate,
        affected_vertex_count,
        refinement_preset == "safe_auto",
        roundtrip_gate,
    )
    refinement.update({
        "texture": texture_refinement,
        "hand_constraints": hand_report,
        "weight_refinement": weight_report,
        "decision": decision,
    })
    if decision["accepted"]:
        method_results[best_method] = candidate
        best = candidate


    output_path = Path(output_path) if output_path is not None else None
    output_validation = None
    texture_validation = None
    if output_path is not None:
        progress("exporting bound GLB and validating geometry and textures")
        build_animated_glb(
            output_path,
            mesh,
            best.rest_vertices,
            best.correspondence.joint_indices,
            best.correspondence.weights,
            animated_reference,
            keep_mhr_debug=keep_mhr_debug,
            double_sided_materials=double_sided_materials,
        )
        output_validation = validate_bound_glb(output_path)
        texture_validation = validate_texture_preservation(mesh, output_path)
        texture_valid = all((
            texture_validation["uv_count_unchanged"],
            texture_validation["texture_images_preserved"],
            texture_validation["material_count_preserved"],
        ))
        if decision["accepted"]:
            decision["glb_validity_evaluated"] = True
            decision["candidate_glb_valid"] = bool(output_validation["valid"] and texture_valid)
            if not decision["candidate_glb_valid"]:
                decision["accepted"] = False
                decision["reason"] = "candidate GLB validation failed; baseline exported"
                method_results[best_method] = baseline
                best = baseline
                build_animated_glb(
                    output_path,
                    mesh,
                    best.rest_vertices,
                    best.correspondence.joint_indices,
                    best.correspondence.weights,
                    animated_reference,
                    keep_mhr_debug=keep_mhr_debug,
                    double_sided_materials=double_sided_materials,
                )
                output_validation = validate_bound_glb(output_path)
                texture_validation = validate_texture_preservation(mesh, output_path)
                texture_valid = all((
                    texture_validation["uv_count_unchanged"],
                    texture_validation["texture_images_preserved"],
                    texture_validation["material_count_preserved"],
                ))
        if not output_validation["valid"]:
            raise ValueError(f"output GLB validation failed: {output_validation['errors']}")
        if not texture_valid:
            raise ValueError(f"output texture validation failed: {texture_validation}")
        progress("GLB export and validation complete")
    else:
        progress("no GLB output requested; binding evaluation complete")

    metrics = {
        "source_name": mesh.source_name,
        "alignment": alignment.metrics,
        "methods": {method: result.metrics for method, result in method_results.items()},
        "best_correspondence_method": best_method,
        "refinement": refinement,
        "best_offset_strategy": "plain_weight_transfer",
        "roundtrip_gate": roundtrip_gate,
        "double_sided_materials": bool(double_sided_materials),
        "output_validation": output_validation,
        "texture_validation": texture_validation,
    }
    progress("binding complete")
    return BindingResult(mesh, alignment, method_results, best_method, output_path, metrics)
