"""Triangles that were pressed to a line when the surface was unfolded."""
import importlib

import numpy as np

EDGE = [[0.9999, 0.50], [0.998, 0.52], [0.9999, 0.55]]  # a quarter of a texel wide, on the unpainted border


def part(merita):
    return importlib.import_module(f"{merita.__name__}.moving_head.flat_uv")


def sheet(pressed=(), n=9):
    """a sheet, one half red and one half blue; the triangles of pressed all lie on the same spot of the border"""
    x, y = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, n))
    points = np.stack((x.ravel(), y.ravel(), 0 * x.ravel()), 1) * 0.02
    uv = np.stack((x.ravel() * 0.8 + 0.05, y.ravel() * 0.8 + 0.1), 1)
    k = np.arange(n * n).reshape(n, n)
    a, b, c, d = k[:-1, :-1].ravel(), k[:-1, 1:].ravel(), k[1:, 1:].ravel(), k[1:, :-1].ravel()
    faces = np.r_[np.c_[a, b, c], np.c_[a, c, d]]
    picture = np.ones((128, 128, 3), "f4")
    picture[:, :57] = (0.7, 0.1, 0.1)
    picture[:, 57:112] = (0.1, 0.1, 0.7)
    for i in pressed:
        points, uv, faces[i] = np.r_[points, points[faces[i]]], np.r_[uv, EDGE], len(points) + np.arange(3)
    return points, uv, faces, picture


def seen(picture, uv, face):
    x, y = (uv[face].mean(0) * 128).astype(int)
    return picture[y, x]


def test_pressed_triangles_take_the_colour_beside_them(merita):
    """two on the same spot of the picture, one from the red half and one from the blue half: no paint there could suit both"""
    points, uv, faces, picture = sheet((57, 62))
    out, n = part(merita).move(uv, points, faces, picture)
    assert n == 2
    assert np.allclose(seen(picture, out, faces[57]), (0.7, 0.1, 0.1)) and np.allclose(seen(picture, out, faces[62]), (0.1, 0.1, 0.7))
    others = np.setdiff1d(np.arange(len(uv)), faces[[57, 62]])
    assert (out[others] == uv[others]).all()


def test_pressed_triangles_that_do_not_show_stay(merita):
    points, uv, faces, picture = sheet((57,))
    picture[:, 112:] = (0.7, 0.1, 0.1)
    assert part(merita).move(uv, points, faces, picture)[1] == 0


def test_an_ordinary_unfolding_stays_as_it_is(merita):
    points, uv, faces, picture = sheet()
    out, n = part(merita).move(uv, points, faces, picture)
    assert n == 0 and out is uv


def test_a_new_character_is_saved_without_the_glints(merita):
    import trimesh
    from PIL import Image

    generate = importlib.import_module(f"{merita.__name__}.generate_nodes")
    points, uv, faces, picture = sheet((57, 62))
    material = trimesh.visual.material.PBRMaterial(baseColorTexture=Image.fromarray((picture * 255).astype("u1")))
    mesh = trimesh.Trimesh(points, faces, process=False)
    mesh.visual = trimesh.visual.TextureVisuals(uv=uv * [1, -1] + [0, 1], material=material)
    assert generate.move_pressed_triangles(mesh) == 2
    assert np.allclose(seen(picture, np.asarray(mesh.visual.uv) * [1, -1] + [0, 1], faces[57]), (0.7, 0.1, 0.1))
    assert generate.move_pressed_triangles(mesh) == 0


def chain():
    """a pressed triangle hangs on a second pressed one, and that one on an ordinary triangle beside the border"""
    points, uv, faces, picture = sheet((57,))
    a, b = faces[57, 0], len(points)
    points = np.r_[points, np.array([[1, 0, 0], [1, 1, 0], [2, 0, 0], [2, 1, 0]]) * 0.02 + 0.1]
    uv = np.r_[uv, [[0.9999, 0.52], [0.9985, 0.51], [0.93, 0.45], [0.93, 0.55]]]
    return points, uv, np.r_[faces, [[a, b, b + 1], [b, b + 2, b + 3]]], picture


def test_no_triangle_is_stretched_when_only_a_part_of_a_chain_is_free(merita):
    points, uv, faces, picture = chain()
    out, n = part(merita).move(uv, points, faces, picture)
    assert (np.ptp(out[faces], axis=1) < 0.15).all() and n == 0


def test_pressed_triangles_with_points_of_their_own_can_move(merita):
    points, uv, faces, picture = chain()
    new, source = part(merita).separate(uv, points, faces, picture.shape)
    assert (source[: len(uv)] == np.arange(len(uv))).all() and (source[new] == faces).all() and len(source) > len(uv)
    out, n = part(merita).move(uv[source], points[source], new, picture)
    assert n >= 1 and np.allclose(seen(picture, out, new[57]), (0.7, 0.1, 0.1))
    assert (np.ptp(out[new], axis=1) < 0.15).all() and (out[new[-1]] == uv[faces[-1]]).all()


def test_a_new_character_gets_points_of_its_own_for_the_glints(merita):
    """the same chain in a character before it is saved: normals and surface stay, the glint goes"""
    import trimesh
    from PIL import Image

    generate = importlib.import_module(f"{merita.__name__}.generate_nodes")
    points, uv, faces, picture = chain()
    look = trimesh.visual.TextureVisuals(uv * [1, -1] + [0, 1], material=trimesh.visual.material.PBRMaterial(baseColorTexture=Image.fromarray((picture * 255).astype("u1"))))
    normals = np.random.default_rng(0).normal(size=points.shape)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    mesh = trimesh.Trimesh(points, faces, vertex_normals=normals, visual=look, process=False)
    assert generate.move_pressed_triangles(mesh) >= 1
    assert (mesh.vertices[mesh.faces] == points[faces]).all() and np.allclose(mesh.vertex_normals[mesh.faces], normals[faces])
    assert len(mesh.visual.uv) == len(mesh.vertices)
    assert np.allclose(seen(picture, mesh.visual.uv * [1, -1] + [0, 1], mesh.faces[57]), (0.7, 0.1, 0.1), atol=0.01)


def test_the_new_points_of_a_file_carry_everything_the_old_ones_had(merita, tmp_path):
    glb = importlib.import_module(f"{merita.__name__}.moving_head.glb_edit")
    points, uv, faces, picture = chain()
    d = dict(asset={"version": "2.0"}, buffers=[{}], bufferViews=[], accessors=[], images=[], textures=[], meshes=[{"primitives": [{}]}])
    w = glb.Writer(d, bytearray())
    joints, bend = (np.arange(4 * len(uv)) % 250).astype("u1").reshape(-1, 4), np.random.default_rng(0).random((len(uv), 3)).astype("f4")
    q = d["meshes"][0]["primitives"][0]
    q["attributes"] = dict(POSITION=w.accessor(points.astype("f4"), "VEC3", None, True), TEXCOORD_0=w.accessor(uv.astype("f4"), "VEC2"), JOINTS_0=w.accessor(joints, "VEC4"))
    q["targets"], q["indices"] = [dict(POSITION=w.accessor(bend, "VEC3", None, True))], w.accessor(faces.astype("u4").ravel(), "SCALAR")
    assert part(merita).separate_file(d, w.b, [q], picture.shape) > 0
    glb.Writer(d, w.b).save(tmp_path / "a.glb")
    d, b = glb.load(str(tmp_path / "a.glb"))
    q = d["meshes"][0]["primitives"][0]
    f = glb.accessor(d, b, q["indices"]).reshape(-1, 3)
    for number, old in ((q["attributes"]["POSITION"], points.astype("f4")), (q["attributes"]["JOINTS_0"], joints), (q["targets"][0]["POSITION"], bend)):
        assert (glb.accessor(d, b, number)[f] == old[faces]).all()
