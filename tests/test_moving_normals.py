"""The light on the face has to follow the expression in viewers that do not work the normals out themselves."""
import importlib

import numpy as np
import pytest
from PIL import Image


@pytest.fixture
def parts(merita):
    return [importlib.import_module(f"{merita.__name__}.moving_head.{name}") for name in ("moving_normals", "glb_edit", "creases", "tidy")]


def document(edit):
    """a flat sheet in two parts that meet at x = 0; the first target bends it into a valley there, the second does nothing"""
    d = {"asset": {"version": "2.0"}, "accessors": [], "bufferViews": [], "buffers": [{}], "images": [], "textures": [], "materials": [{"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}], "animations": []}
    b = bytearray()
    w, primitives, everything = edit.Writer(d, b), [], []
    for side in (-1, 1):
        x, y = np.meshgrid(np.linspace(0, side, 9), np.linspace(0, 1, 5))
        p = np.stack((x.ravel(), y.ravel(), np.zeros(x.size)), 1)
        i = np.arange(x.size).reshape(x.shape)
        f = np.concatenate([np.stack(t, -1).reshape(-1, 3) for t in ((i[:-1, :-1], i[:-1, 1:], i[1:, 1:]), (i[:-1, :-1], i[1:, 1:], i[1:, :-1]))])
        f = f if side > 0 else f[:, ::-1]
        move = np.zeros_like(p)
        move[:, 2] = 0.5 * np.maximum(np.abs(p[:, 0]) - 0.5, 0)
        everything.append((p, f, move))
        primitives.append({
            "attributes": {"POSITION": w.accessor(p.astype("f4"), "VEC3", 34962, True), "NORMAL": w.accessor(np.tile(np.array([0, 0, 1], "f4"), (len(p), 1)), "VEC3", 34962)},
            "indices": w.accessor(f.astype("u4").ravel(), "SCALAR", 34963),
            "targets": [{"POSITION": w.accessor(x.astype("f4"), "VEC3", 34962, True)} for x in (move, 0 * move)],
            "material": 0,
        })  # fmt: skip
    d["meshes"] = [{"name": "sheet", "primitives": primitives}]
    d["nodes"] = [{"mesh": 0}]
    w.png(Image.new("RGB", (2, 2)))
    time = w.accessor(np.array([0, 1], "f4"), "SCALAR")
    d["animations"] = [{"samplers": [{"input": time, "output": w.accessor(np.zeros(4, "f4"), "SCALAR")}], "channels": [{"sampler": 0, "target": {"node": 0, "path": "weights"}}]}]
    return d, b, everything


def test_the_normals_of_an_expression_are_those_of_the_moved_surface(parts):
    normals, edit, creases, _ = parts
    d, b, everything = document(edit)
    assert normals.add_moving_normals(d, b) == 2
    for q, (p, f, move) in zip(d["meshes"][0]["primitives"], everything):
        now = edit.accessor(d, b, q["targets"][0]["NORMAL"]) + [0, 0, 1]
        assert np.allclose(now, creases.normals(p + move, f), atol=0.011)
        assert not edit.accessor(d, b, q["targets"][1]["NORMAL"]).any()
        assert d["accessors"][q["targets"][0]["NORMAL"]]["sparse"]["count"] < len(p)


def test_the_light_stays_whole_where_two_parts_meet(parts):
    normals, edit, _, _ = parts
    points = np.array([[0, 0, 0], [0, 1, 0], [1, 0, 0], [0, 0, 0], [0, 1, 0], [-1, 0, 0]], float)
    move = np.array([[0, 0, 0]] * 2 + [[0, 0, 1]] + [[0, 0, 0]] * 3, float)
    change = next(normals.turned(points, np.array([[0, 2, 1], [3, 4, 5]]), [move], np.tile([0, 0, 1.0], (6, 1))))
    assert np.allclose(change[:2], change[3:5]) and np.abs(change[0]).max() > 0.1


def test_the_last_step_keeps_them_and_can_be_repeated(parts, tmp_path):
    normals, edit, _, tidy = parts
    d, b, _ = document(edit)
    edit.Writer(d, b).save(tmp_path / "a.glb")
    tidy.tidy(str(tmp_path / "a.glb"), str(tmp_path / "b.glb"))
    tidy.tidy(str(tmp_path / "b.glb"), str(tmp_path / "c.glb"))
    once, twice = [edit.load(tmp_path / f"{k}.glb") for k in "bc"]
    assert len(once[1]) == len(twice[1])
    for q, r in zip(once[0]["meshes"][0]["primitives"], twice[0]["meshes"][0]["primitives"]):
        for t, u in zip(q["targets"], r["targets"]):
            assert np.array_equal(edit.accessor(*once, t["NORMAL"]), edit.accessor(*twice, u["NORMAL"]))
    assert edit.accessor(*twice, twice[0]["meshes"][0]["primitives"][0]["targets"][0]["NORMAL"]).any()


def test_every_accessor_has_its_data_and_offsets_written_out(parts, tmp_path):
    """F3D (VTK) refuses a file that leaves them out, though glTF allows it"""
    _, edit, _, tidy = parts
    d, b, _ = document(edit)
    edit.Writer(d, b).save(tmp_path / "a.glb")
    tidy.tidy(str(tmp_path / "a.glb"), str(tmp_path / "b.glb"))
    d, b = edit.load(tmp_path / "b.glb")
    assert all("bufferView" in a for a in d["accessors"])
    lists = [a["sparse"][k] for a in d["accessors"] if "sparse" in a for k in ("indices", "values")]
    assert lists and all(x["byteOffset"] == 0 for x in lists)
    zeros = {a["bufferView"] for a in d["accessors"] if "sparse" in a}
    assert len(zeros) == 1 and d["bufferViews"][zeros.pop()]["byteStride"] == 12  # shared, so it needs a stride


def test_a_sparse_accessor_reads_as_written_with_and_without_its_zeros(parts):
    _, edit, _, _ = parts
    d, b = {"accessors": [], "bufferViews": []}, bytearray()
    w, x = edit.Writer(d, b), np.array([[1, 2, 3], [4, 5, 6]], "f4")
    full = np.zeros((7, 3), "f4")
    full[[2, 5]] = x
    i, empty = w.sparse(np.array([2, 5]), x, 7, "VEC3"), w.sparse(np.array([], int), x[:0], 7, "VEC3")
    assert np.array_equal(edit.accessor(d, b, i), full) and not edit.accessor(d, b, empty).any()
    del d["accessors"][i]["bufferView"]  # as version 0.2.0 wrote it
    assert np.array_equal(edit.accessor(d, b, i), full)
