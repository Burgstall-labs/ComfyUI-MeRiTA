import numpy as np
from glb_fixture import write_fixture_glb


def _with_faults(merita, tmp_path):
    from importlib import import_module
    glb = import_module(f"{merita.__name__}.mhr_binding.glb")
    export = import_module(f"{merita.__name__}.moving_head.glb_edit")
    path = tmp_path / "a.glb"
    write_fixture_glb(path)
    document, binary = export.load(str(path))
    writer = export.Writer(document, binary)
    attributes = document["meshes"][0]["primitives"][0]["attributes"]
    normals = export.accessor(document, binary, attributes["NORMAL"])
    normals[2] = 0
    attributes["NORMAL"] = writer.accessor(normals, "VEC3", 34962)
    joints = np.array([[3, 7, 0, 0]] * 4, "u1")
    attributes["JOINTS_0"] = writer.accessor(joints, "VEC4", 34962)
    attributes["WEIGHTS_0"] = writer.accessor(np.array([[1, 0, 0, 0], [0.5, 0.5, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0]], "f4"), "VEC4", 34962)
    document["samplers"] = []
    writer.save(str(path))
    return glb, path.read_bytes()


def test_faults_that_validators_report_are_repaired(merita, tmp_path):
    from importlib import import_module
    glb, data = _with_faults(merita, tmp_path)
    conform = import_module(f"{merita.__name__}.mhr_binding.conform").conform_glb
    fixed, report = conform(data)
    document, binary = glb.read_glb_bytes(fixed)
    attributes = document["meshes"][0]["primitives"][0]["attributes"]
    assert "samplers" not in document
    assert np.allclose(glb.read_accessor(document, binary, attributes["NORMAL"]), [0, 0, 1])
    assert glb.read_accessor(document, binary, attributes["JOINTS_0"]).tolist() == [[3, 0, 0, 0], [3, 7, 0, 0], [3, 0, 0, 0], [3, 0, 0, 0]]
    assert report == {"normals_repaired": 1, "unused_joint_indices_cleared": 3, "empty_lists_removed": ["samplers"]}
    again, report = conform(fixed)
    assert again == fixed and not any(report.values())


def test_the_rest_of_the_file_stays_the_same(merita, tmp_path):
    from importlib import import_module
    glb, data = _with_faults(merita, tmp_path)
    fixed, _ = import_module(f"{merita.__name__}.mhr_binding.conform").conform_glb(data)
    (a, x), (b, y) = glb.read_glb_bytes(data), glb.read_glb_bytes(fixed)
    p, q = a["meshes"][0]["primitives"][0], b["meshes"][0]["primitives"][0]
    for name in ("POSITION", "TEXCOORD_0", "WEIGHTS_0"):
        assert np.array_equal(glb.read_accessor(a, x, p["attributes"][name]), glb.read_accessor(b, y, q["attributes"][name]))
    assert np.array_equal(glb.read_accessor(a, x, p["indices"]), glb.read_accessor(b, y, q["indices"]))
    assert {**a, "samplers": None} == {**b, "samplers": None}
