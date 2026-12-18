from copy import deepcopy
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

from mhr_binding.correspondence import SurfaceCorrespondence, find_coincident_vertex_groups
from mhr_binding.mesh import GeneratedHumanMesh, GeneratedTexture
from mhr_binding.pipeline import _candidate_decision
from mhr_binding.refinement import (
    _occupied_texels,
    apply_hand_constraints,
    refine_texture_gutters,
    refine_unstable_weights,
    resolve_refinement_settings,
)
from mhr_binding.skinning import SkinnedMeshFrame, forward_skin


def _png(pixels):
    output = BytesIO()
    Image.fromarray(pixels, "RGBA").save(output, format="PNG")
    return output.getvalue()


def _texture_mesh(kind=None):
    vertices = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ])
    faces = np.array([[0, 1, 2]])
    uv = np.array([[0.25, 0.25], [0.55, 0.25], [0.25, 0.55]])
    occupied = _occupied_texels(uv, faces, 24, 24)
    pixels = np.zeros((24, 24, 4), dtype=np.uint8)
    pixels[occupied] = [220, 40, 20, 255]
    material_texture = {"index": 0}
    if kind == "transform":
        material_texture["extensions"] = {"KHR_texture_transform": {"offset": [0.1, 0.0]}}
    sampler = {"wrapS": 10497} if kind == "repeat" else {}
    texture_definition = {"source": 0, "sampler": 0}
    mime_type = "image/ktx2" if kind == "ktx2" else "image/png"
    data = b"\xabKTX 20\xbb\r\n\x1a\n" if kind == "ktx2" else _png(pixels)
    texture = GeneratedTexture(
        texture_index=0,
        image_index=0,
        mime_type=mime_type,
        data=data,
        texture=texture_definition,
        image={"mimeType": mime_type},
    )
    mesh = GeneratedHumanMesh(
        vertices=vertices,
        faces=faces,
        normals=None,
        uv=uv,
        materials=[{"pbrMetallicRoughness": {"baseColorTexture": material_texture}}],
        textures=[texture],
        source_name="fixture",
        face_materials=np.array([0]),
        metadata={"samplers": [sampler]},
    )
    return mesh, occupied, pixels


def _frame(vertices, joint_indices, joint_count, matrices=None):
    vertices = np.asarray(vertices, dtype=np.float64)
    if matrices is None:
        matrices = np.tile(np.eye(4), (joint_count, 1, 1))
    return SkinnedMeshFrame(
        path=Path("fixture.glb"),
        document={},
        binary=b"",
        animation_index=None,
        time=0.0,
        mesh_node=0,
        mesh_index=0,
        primitive_index=0,
        skin_index=0,
        rest_vertices=vertices,
        morphed_vertices=vertices,
        posed_vertices=vertices,
        faces=np.array([[0, 1, 2]]),
        joint_indices=np.asarray(joint_indices, dtype=np.int64),
        weights=np.ones(np.asarray(joint_indices).shape, dtype=np.float64),
        joint_nodes=np.arange(joint_count),
        inverse_bind_matrices=np.tile(np.eye(4), (joint_count, 1, 1)),
        joint_skin_matrices_world=np.asarray(matrices, dtype=np.float64),
        mesh_world_matrix=np.eye(4),
        node_world_matrices={index: np.eye(4) for index in range(joint_count)},
        morph_weights=None,
    )


def test_safe_auto_settings_and_uv_dilation_preserve_mesh_and_sampled_texels():
    settings = resolve_refinement_settings("safe_auto")
    assert settings["resolved"] == {
        "uv_gutter_px": 8,
        "hand_constraints": True,
        "weight_refinement": "conservative",
    }

    mesh, occupied, original_pixels = _texture_mesh()
    vertices = mesh.vertices.copy()
    faces = mesh.faces.copy()
    uv = mesh.uv.copy()
    materials = deepcopy(mesh.materials)

    report = refine_texture_gutters(mesh, 4)

    with Image.open(BytesIO(mesh.textures[0].data)) as image:
        processed = np.asarray(image.convert("RGBA"))
    assert report["status"] == "applied"
    assert report["affected_pixel_count"] > 0
    np.testing.assert_array_equal(processed[occupied], original_pixels[occupied])
    assert np.any(processed[~occupied, 3] > 0)
    np.testing.assert_array_equal(mesh.vertices, vertices)
    np.testing.assert_array_equal(mesh.faces, faces)
    np.testing.assert_array_equal(mesh.uv, uv)
    assert mesh.materials == materials
    assert mesh.textures[0].mime_type == "image/png"


def test_unsafe_texture_inputs_skip_with_actionable_reasons():
    expected = {
        "ktx2": "Basis/KTX2",
        "transform": "KHR_texture_transform",
        "repeat": "repeating UV wrap",
    }
    for kind, reason in expected.items():
        mesh, _, _ = _texture_mesh(kind)
        original = mesh.textures[0].data
        report = refine_texture_gutters(mesh, 8)
        assert report["status"] == "skipped"
        assert reason in report["images"][0]["reason"]
        assert mesh.textures[0].data == original

    mesh, _, _ = _texture_mesh()
    mesh.textures[0].data = b"not an image"
    report = refine_texture_gutters(mesh, 8)
    assert report["status"] == "skipped"
    assert "cannot be decoded" in report["images"][0]["reason"]


def test_hand_constraints_replace_contact_assignments_with_correct_side_weights():
    mhr_vertices = np.array([
        [1.0, 1.0, 0.0],
        [-1.0, 1.0, 0.0],
        [1.0, 1.0, 0.0],
        [-1.0, 1.0, 0.0],
        [0.0, 0.0, 0.0],
    ])
    source = _frame(mhr_vertices, [[0], [1], [2], [3], [2]], 4)
    points = mhr_vertices[:2].copy()
    correspondence = SurfaceCorrespondence(
        method="fixture",
        triangle_ids=np.zeros(2, dtype=np.int64),
        barycentric=np.tile([1.0, 0.0, 0.0], (2, 1)),
        surface_points=points.copy(),
        surface_normals=np.tile([0.0, 0.0, 1.0], (2, 1)),
        distances=np.zeros(2),
        signed_offsets=np.zeros(2),
        normal_agreement=None,
        joint_indices=np.array([[2, 0, 0, 0], [3, 0, 0, 0]]),
        weights=np.array([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]),
        dominant_joints=np.array([2, 3]),
    )
    groups = find_coincident_vertex_groups(points, 1e-6)

    constrained, report = apply_hand_constraints(
        correspondence,
        points,
        source,
        np.array([True, True, False, False, False]),
        groups,
        4,
    )

    assert report["status"] == "applied"
    assert report["affected_vertex_count"] == 2
    np.testing.assert_array_equal(constrained.dominant_joints, [0, 1])
    np.testing.assert_allclose(constrained.weights.sum(axis=1), 1.0)


def test_local_weight_smoothing_reduces_stretch_and_collapse_and_keeps_seams_locked():
    vertices = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0],
    ])
    faces = np.array([[0, 1, 2], [4, 2, 3]])
    source = _frame(vertices, [[0], [0], [0], [0], [0]], 2)
    source.faces = faces
    target_matrices = np.tile(np.eye(4), (2, 1, 1))
    target_matrices[1, :3, 3] = [3.0, -0.9, 0.0]
    target = _frame(vertices, [[0], [0], [0], [0], [0]], 2, target_matrices)
    target.faces = faces
    joint_indices = np.array([[0, 0], [0, 0], [1, 0], [0, 0], [0, 0]])
    weights = np.array([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [1.0, 0.0]])
    correspondence = SurfaceCorrespondence(
        method="fixture",
        triangle_ids=np.zeros(5, dtype=np.int64),
        barycentric=np.tile([1.0, 0.0, 0.0], (5, 1)),
        surface_points=vertices.copy(),
        surface_normals=np.tile([0.0, 0.0, 1.0], (5, 1)),
        distances=np.zeros(5),
        signed_offsets=np.zeros(5),
        normal_agreement=None,
        joint_indices=joint_indices,
        weights=weights,
        dominant_joints=joint_indices[:, 0],
    )
    groups = find_coincident_vertex_groups(vertices, 1e-6)

    refined, report = refine_unstable_weights(
        correspondence,
        vertices,
        vertices,
        [target],
        faces,
        source,
        groups,
        "strong",
        2,
    )
    before = forward_skin(vertices, joint_indices, weights, target_matrices)
    after = forward_skin(vertices, refined.joint_indices, refined.weights, target_matrices)
    edges = np.unique(np.sort(np.vstack((faces[:, (0, 1)], faces[:, (1, 2)], faces[:, (2, 0)])), axis=1), axis=0)
    source_lengths = np.linalg.norm(vertices[edges[:, 0]] - vertices[edges[:, 1]], axis=1)
    before_stretch = np.max(np.linalg.norm(before[edges[:, 0]] - before[edges[:, 1]], axis=1) / np.maximum(source_lengths, 1e-8))
    after_stretch = np.max(np.linalg.norm(after[edges[:, 0]] - after[edges[:, 1]], axis=1) / np.maximum(source_lengths, 1e-8))
    source_area = np.linalg.norm(np.cross(vertices[faces[:, 1]] - vertices[faces[:, 0]], vertices[faces[:, 2]] - vertices[faces[:, 0]]), axis=1)
    before_area = np.linalg.norm(np.cross(before[faces[:, 1]] - before[faces[:, 0]], before[faces[:, 2]] - before[faces[:, 0]]), axis=1) / source_area
    after_area = np.linalg.norm(np.cross(after[faces[:, 1]] - after[faces[:, 0]], after[faces[:, 2]] - after[faces[:, 0]]), axis=1) / source_area

    assert report["status"] == "applied"
    assert after_stretch < before_stretch
    assert np.min(after_area) > np.min(before_area)
    np.testing.assert_allclose(refined.weights.sum(axis=1), 1.0)
    np.testing.assert_allclose(after[0], after[4], atol=1e-12)


def test_rigid_rotation_is_not_detected_as_a_triangle_flip():
    vertices = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ])
    faces = np.array([[0, 1, 2]])
    source = _frame(vertices, [[0], [0], [0]], 1)
    rotation = np.eye(4)[None]
    rotation[0, 0, 0] = -1.0
    rotation[0, 2, 2] = -1.0
    target = _frame(vertices, [[0], [0], [0]], 1, rotation)
    correspondence = SurfaceCorrespondence(
        method="fixture",
        triangle_ids=np.zeros(3, dtype=np.int64),
        barycentric=np.tile([1.0, 0.0, 0.0], (3, 1)),
        surface_points=vertices.copy(),
        surface_normals=np.tile([0.0, 0.0, 1.0], (3, 1)),
        distances=np.zeros(3),
        signed_offsets=np.zeros(3),
        normal_agreement=None,
        joint_indices=np.zeros((3, 1), dtype=np.int64),
        weights=np.ones((3, 1)),
        dominant_joints=np.zeros(3, dtype=np.int64),
    )

    _, report = refine_unstable_weights(
        correspondence,
        vertices,
        vertices,
        [target],
        faces,
        source,
        find_coincident_vertex_groups(vertices, 1e-6),
        "conservative",
        1,
    )

    assert report["status"] == "skipped"
    assert report["flipped_triangle_events"] == 0


def _decision_result(edge, collapse, flips, seam):
    return SimpleNamespace(metrics={
        "correspondence": {"p95_surface_distance": 0.01},
        "roundtrip": {"p95_over_height": 1e-14},
        "motion_agreement": {"p95_over_height": 0.01, "exploding": False},
        "edge_deformation": {"p99_9_ratio": edge},
        "triangle_deformation": {
            "triangles_under_0_2x": collapse,
            "flipped_triangle_events": flips,
        },
        "seam_continuity": {"max_opening_m": seam},
    })


def test_safe_auto_rolls_back_a_candidate_that_worsens_seam_continuity():
    baseline = _decision_result(3.0, 2, 0, 0.0)
    candidate = _decision_result(2.0, 2, 0, 0.002)

    decision = _candidate_decision(baseline, candidate, 12, True, 1e-6)

    assert decision["improvements"]["edge_stretch"]
    assert not decision["gates"]["seam_continuity_not_worse"]
    assert not decision["accepted"]
    assert decision["reason"] == "candidate worsened a protected metric"


def test_safe_auto_accepts_material_deformation_improvement():
    baseline = _decision_result(6.7, 6500, 62000, 0.0)
    candidate = _decision_result(6.1, 6620, 58500, 1e-15)

    decision = _candidate_decision(baseline, candidate, 1000, True, 1e-6)

    assert decision["accepted"]
    assert decision["material_deformation_tolerance"] == 0.02
    assert decision["gates"]["triangle_collapse_not_materially_worse"]


def test_strong_accepts_reported_material_tradeoffs():
    baseline = _decision_result(3.0, 2, 0, 0.0)
    candidate = _decision_result(2.5, 5, 1, 1e-15)

    decision = _candidate_decision(baseline, candidate, 1000, False, 1e-6)

    assert decision["accepted"]
    assert not decision["gates"]["triangle_collapse_not_materially_worse"]
    assert "triangle_collapse_not_materially_worse" not in decision["required_gates"]
    assert decision["reason"] == "candidate passed refinement gates"
