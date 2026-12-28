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


def test_the_head_nodes_save_repaired_files(merita, folders, tmp_path, monkeypatch):
    import json
    from importlib import import_module
    from io import BytesIO
    from pathlib import Path

    import torch
    from comfy_api.latest import Types
    glb, data = _with_faults(merita, tmp_path)
    nodes, pipeline = merita.head_nodes, import_module(f"{merita.__name__}.moving_head.pipeline")

    def fake(*arguments):
        out = [a for a in arguments if isinstance(a, Path) and a.name in ("face.glb", "hair.glb")][-1]
        out.write_bytes(data)
        return {"step": "done"}

    monkeypatch.setattr(pipeline, "make_face", fake)
    monkeypatch.setattr(pipeline, "make_hair", fake)
    monkeypatch.setattr(nodes, "_problem", lambda: None)
    picture, mask, head = torch.zeros(1, 1024, 1024, 3), torch.zeros(1, 1024, 1024), {"folder": str(tmp_path), "portraits": {}}
    face = nodes.MeRiTA_BuildFace.execute([head], [None], [picture] * 3).result
    hair = nodes.MeRiTA_PortraitHair.execute([Types.File3D(BytesIO(data), file_format="glb")], [head], [None], [picture], [mask] * 3, [mask] * 3, [mask], [mask]).result
    for saved, report in (face, hair):
        document, _ = glb.read_glb_bytes(saved.get_bytes())
        assert "samplers" not in document
        assert json.loads(report)["step"] == "done" and json.loads(report)["glb_repairs"]["unused_joint_indices_cleared"] == 3


def test_a_bald_head_goes_through_the_hair_step_as_it_is(merita, tmp_path, monkeypatch):
    from importlib import import_module
    pipeline = import_module(f"{merita.__name__}.moving_head.pipeline")
    hair = import_module(f"{merita.__name__}.moving_head.portrait_hair")

    def bald(*a):
        raise hair.NoHair("The portraits show no hair.")

    monkeypatch.setattr(pipeline, "photo_hair", bald)
    (tmp_path / "face.glb").write_bytes(b"the face")
    report = pipeline.make_hair(tmp_path / "face.glb", tmp_path, {}, {}, {}, {}, tmp_path, tmp_path / "out.glb")
    assert (tmp_path / "out.glb").read_bytes() == b"the face" and report["skipped"] == "The portraits show no hair."
