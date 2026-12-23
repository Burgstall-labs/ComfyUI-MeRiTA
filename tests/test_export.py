import pytest
import json
import struct

import numpy as np

from glb_fixture import write_fixture_glb
from mhr_binding.adapters import load_pixal3d_mesh
from mhr_binding.export import _complete_export_normals, build_animated_glb
from mhr_binding.pipeline import bind_generated_mesh
from mhr_binding.skinning import load_skinned_mesh_frame
from mhr_binding.validation import validate_bound_glb, validate_texture_preservation
from mhr_binding.glb import _scene_node_matrices, read_glb
from mhr_binding.export import _write_glb


def write_mhr_fixture_glb(path):
    binary = bytearray()
    views = []
    accessors = []

    def add_accessor(array, component_type, value_type, target=None):
        array = np.ascontiguousarray(array)
        while len(binary) % 4:
            binary.append(0)
        view = {"buffer": 0, "byteOffset": len(binary), "byteLength": array.nbytes}
        if target is not None:
            view["target"] = target
        views.append(view)
        binary.extend(array.tobytes())
        accessors.append({
            "bufferView": len(views) - 1,
            "componentType": component_type,
            "count": len(array),
            "type": value_type,
        })
        return len(accessors) - 1

    positions = add_accessor(np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype="<f4"), 5126, "VEC3", 34962)
    normals = add_accessor(np.tile([0, 0, 1], (3, 1)).astype("<f4"), 5126, "VEC3", 34962)
    joints = add_accessor(np.zeros((3, 4), dtype="u1"), 5121, "VEC4", 34962)
    weights = add_accessor(np.tile([1, 0, 0, 0], (3, 1)).astype("<f4"), 5126, "VEC4", 34962)
    indices = add_accessor(np.array([0, 1, 2], dtype="<u2"), 5123, "SCALAR", 34963)
    morph = add_accessor(np.tile([0, 0, 0.1], (3, 1)).astype("<f4"), 5126, "VEC3", 34962)
    inverse_bind = add_accessor(np.eye(4, dtype="<f4").reshape(1, 16), 5126, "MAT4")
    times = add_accessor(np.array([0, 1], dtype="<f4"), 5126, "SCALAR")
    translations = add_accessor(np.array([[0, 0, 0], [0.1, 0, 0]], dtype="<f4"), 5126, "VEC3")
    morph_weights = add_accessor(np.array([0, 1], dtype="<f4"), 5126, "SCALAR")

    document = {
        "asset": {"version": "2.0", "generator": "synthetic-mhr"},
        "buffers": [{"byteLength": len(binary)}],
        "bufferViews": views,
        "accessors": accessors,
        "meshes": [{
            "weights": [0.0],
            "primitives": [{
                "attributes": {"POSITION": positions, "NORMAL": normals, "JOINTS_0": joints, "WEIGHTS_0": weights},
                "indices": indices,
                "targets": [{"POSITION": morph}],
            }],
        }],
        "nodes": [
            {"name": "track", "children": [1, 2]},
            {"name": "bone", "translation": [0, 0, 0]},
            {"name": "mesh", "mesh": 0, "skin": 0},
        ],
        "skins": [{"joints": [1], "skeleton": 1, "inverseBindMatrices": inverse_bind}],
        "animations": [{
            "samplers": [
                {"input": times, "output": translations, "interpolation": "LINEAR"},
                {"input": times, "output": morph_weights, "interpolation": "LINEAR"},
            ],
            "channels": [
                {"sampler": 0, "target": {"node": 1, "path": "translation"}},
                {"sampler": 1, "target": {"node": 2, "path": "weights"}},
            ],
        }],
        "scenes": [{"nodes": [0]}],
        "scene": 0,
    }
    json_chunk = json.dumps(document, separators=(",", ":")).encode()
    json_chunk += b" " * (-len(json_chunk) % 4)
    binary.extend(b"\0" * (-len(binary) % 4))
    total = 12 + 8 + len(json_chunk) + 8 + len(binary)
    path.write_bytes(
        struct.pack("<4sII", b"glTF", 2, total)
        + struct.pack("<II", len(json_chunk), 0x4E4F534A)
        + json_chunk
        + struct.pack("<II", len(binary), 0x004E4942)
        + binary
    )


def test_bound_glb_preserves_texture_and_reuses_animation(tmp_path):
    source_path = tmp_path / "source.glb"
    mhr_path = tmp_path / "mhr.glb"
    output_path = tmp_path / "bound.glb"
    write_fixture_glb(source_path)
    write_mhr_fixture_glb(mhr_path)
    mesh = load_pixal3d_mesh(source_path)
    animated_mhr = load_skinned_mesh_frame(mhr_path, animation_index=0, time=0.5)
    joint_indices = np.zeros((len(mesh.vertices), 8), dtype=np.int64)
    weights = np.zeros((len(mesh.vertices), 8), dtype=np.float32)
    weights[:, 0] = 1.0

    build_animated_glb(
        output_path,
        mesh,
        mesh.vertices,
        joint_indices,
        weights,
        animated_mhr,
        double_sided_materials=True,
    )

    structure = validate_bound_glb(output_path)
    texture = validate_texture_preservation(mesh, output_path)
    document, _ = read_glb(output_path)
    channels = document["animations"][0]["channels"]
    reloaded = load_skinned_mesh_frame(output_path, animation_index=0, time=0.5)

    assert structure["valid"], structure["errors"]
    assert structure["skin_count"] == 1
    assert structure["animation_count"] == 1
    assert structure["trimesh_geometry_count"] == 1
    assert texture["uv_count_unchanged"]
    assert texture["texture_images_preserved"]
    assert all(channel["target"]["path"] != "weights" for channel in channels)
    assert document["materials"][-1]["doubleSided"] is True
    assert reloaded.rest_vertices.shape == mesh.vertices.shape
    assert reloaded.joint_nodes.tolist() == [1]


def test_bound_glb_normalizes_mhr_nodes_and_promotes_mesh_from_identity_wrapper(tmp_path):
    source_path = tmp_path / "source.glb"
    mhr_path = tmp_path / "mhr.glb"
    output_path = tmp_path / "bound.glb"
    write_fixture_glb(source_path)
    write_mhr_fixture_glb(mhr_path)
    document, binary = read_glb(mhr_path)
    document["nodes"][1]["rotation"] = [7.0e-8, -4.0e-7, 9.0e-8, 1.0000001192092896]
    _write_glb(mhr_path, document, binary)
    mesh = load_pixal3d_mesh(source_path)
    animated_mhr = load_skinned_mesh_frame(mhr_path, animation_index=0, time=0.5)
    before = _scene_node_matrices(animated_mhr.document)
    joints = np.zeros((len(mesh.vertices), 8), dtype=np.int64)
    weights = np.zeros((len(mesh.vertices), 8), dtype=np.float32)
    weights[:, 0] = 1.0

    build_animated_glb(output_path, mesh, mesh.vertices, joints, weights, animated_mhr)

    result, _ = read_glb(output_path)
    after = _scene_node_matrices(result)
    rotation = np.asarray(result["nodes"][1]["rotation"], dtype=np.float64)
    assert np.max(np.abs(rotation)) <= 1.0
    assert np.linalg.norm(rotation) == pytest.approx(1.0, abs=2e-16)
    np.testing.assert_allclose(after[2], before[2], atol=1e-15, rtol=0)
    assert 2 in result["scenes"][0]["nodes"]
    assert 2 not in result["nodes"][0]["children"]


def test_comparative_pipeline_enforces_roundtrip_and_exports_best_method(tmp_path):
    source_path = tmp_path / "source.glb"
    mhr_path = tmp_path / "mhr.glb"
    output_path = tmp_path / "bound.glb"
    t_pose_path = tmp_path / "bound_t_pose.glb"
    write_fixture_glb(source_path)
    write_mhr_fixture_glb(mhr_path)
    mesh = load_pixal3d_mesh(source_path)
    source_mhr = load_skinned_mesh_frame(mhr_path, animation_index=0, time=0.5)

    result = bind_generated_mesh(
        mesh,
        source_mhr,
        mhr_path,
        output_path=output_path,
        refine_icp=False,
        motion_sample_count=3,
    )
    best = result.method_results[result.best_method]
    build_animated_glb(
        t_pose_path,
        mesh,
        best.rest_vertices,
        best.correspondence.joint_indices,
        best.correspondence.weights,
        source_mhr,
    )
    animated_reload = load_skinned_mesh_frame(output_path, animation_index=0, time=0.0)
    t_pose_reload = load_skinned_mesh_frame(t_pose_path, animation_index=0, time=0.0)

    assert result.best_method in result.method_results
    assert result.metrics["output_validation"]["valid"]
    assert result.metrics["texture_validation"]["texture_images_preserved"]
    assert all(method["roundtrip_gate_passed"] for method in result.metrics["methods"].values())
    assert max(method["roundtrip"]["max"] for method in result.metrics["methods"].values()) < 1e-12
    assert all("seam_continuity" in method for method in result.metrics["methods"].values())
    assert validate_bound_glb(t_pose_path)["valid"]
    assert validate_texture_preservation(mesh, t_pose_path)["texture_images_preserved"]
    np.testing.assert_allclose(animated_reload.rest_vertices, t_pose_reload.rest_vertices)
    np.testing.assert_array_equal(animated_reload.joint_indices, t_pose_reload.joint_indices)
    np.testing.assert_allclose(animated_reload.weights, t_pose_reload.weights)
    assert result.metrics["refinement"]["requested"]["refinement_preset"] == "safe_auto"


def test_binding_cancellation_stops_before_next_method_and_export(tmp_path, monkeypatch):
    import mhr_binding.pipeline as pipeline
    source_path, mhr_path = tmp_path / "source.glb", tmp_path / "mhr.glb"
    write_fixture_glb(source_path)
    write_mhr_fixture_glb(mhr_path)
    mesh = load_pixal3d_mesh(source_path)
    source = load_skinned_mesh_frame(mhr_path, animation_index=0, time=.5)
    completed = []
    evaluate = pipeline._evaluate_correspondence
    def measured(*args, **kwargs):
        result = evaluate(*args, **kwargs)
        completed.append(True)
        return result
    class Cancelled(Exception):
        pass
    def cancelled():
        if completed:
            raise Cancelled("user interrupt")
    monkeypatch.setattr(pipeline, '_evaluate_correspondence', measured)
    output = tmp_path / 'never_export.glb'
    with pytest.raises(Cancelled):
        pipeline.bind_generated_mesh(mesh, source, mhr_path, output_path=output,
            refine_icp=False, motion_sample_count=3, cancel_check=cancelled)
    assert len(completed) == 1
    assert not output.exists()


def test_binding_preexisting_cancellation_prevents_input_work(tmp_path):
    class Cancelled(Exception):
        pass
    def cancelled():
        raise Cancelled()
    with pytest.raises(Cancelled):
        bind_generated_mesh(None, None, tmp_path/'missing.glb', cancel_check=cancelled)
    with pytest.raises(TypeError, match='cancel_check'):
        bind_generated_mesh(None, None, tmp_path/'missing.glb', cancel_check=True)


def _arch(split):
    """Half a tube of 24 strips; with split the two halves meet in doubled vertices, as at a texture seam or the neck joint."""
    angles = np.linspace(0, np.pi, 25)
    ring = np.stack((np.cos(angles), np.sin(angles)), axis=1)
    halves = [(0, 13), (12, 25)] if split else [(0, 25)]
    vertices, faces, start = [], [], 0
    for first, last in halves:
        n = last - first
        vertices += [np.column_stack((ring[first:last], np.full(n, z))) for z in (0., 1.)]
        a = start + np.arange(n - 1)
        faces += [np.column_stack((a, a + n, a + 1)), np.column_stack((a + 1, a + n, a + n + 1))]
        start += 2 * n
    return np.concatenate(vertices), np.concatenate(faces)


def test_normals_are_continuous_across_doubled_vertices():
    whole, split = _arch(False), _arch(True)
    expected, _ = _complete_export_normals(*whole)
    normals, report = _complete_export_normals(*split)
    for position in ((0., 1., 0.), (0., 1., 1.)):
        rows = np.flatnonzero(np.linalg.norm(split[0] - position, axis=1) < 1e-9)
        row = np.flatnonzero(np.linalg.norm(whole[0] - position, axis=1) < 1e-9)
        assert len(rows) == 2 and len(row) == 1
        np.testing.assert_allclose(normals[rows], np.repeat(expected[row], 2, axis=0), atol=1e-6)
    assert report["doubled_rows_joined"] == 4


def test_normals_of_coincident_opposite_walls_stay_apart():
    vertices, faces = _arch(False)
    normals, _ = _complete_export_normals(np.concatenate((vertices, vertices)), np.concatenate((faces, faces[:, ::-1] + len(vertices))))
    single, _ = _complete_export_normals(vertices, faces)
    np.testing.assert_allclose(normals, np.concatenate((single, -single)), atol=1e-6)
