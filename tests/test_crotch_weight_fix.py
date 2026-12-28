import numpy as np
import pytest

from mhr_binding.crotch_weight_fix import fix_crotch_weights
from mhr_binding.export import _write_glb
from mhr_binding.glb_scene import evaluate_glb_scene
from rig_fixture import _Writer

PELVIS, HIPS, KNEES = 1, (2, 18), (3, 19)
STEP, CROTCH = .005, .87  # hips at y = 1, knees at y = .6


def _write_trousers(path, parted=True):
    """Trousers as a front and a back sheet that meet at the outline. Each half follows its own leg, as MHR's weights do;
    the animation kicks one leg 80 degrees out to the side."""
    writer = _Writer()
    xs, ys = np.arange(-34, 35) * STEP, np.arange(.5, 1.15, STEP)
    x, y = (g.ravel() for g in np.meshgrid(xs, ys))
    edge = .17 - np.abs(x)  # distance to the outline
    if parted:
        edge = np.minimum(edge, np.where(y < CROTCH - 1e-6, np.abs(x) - 1.01 * STEP - .2 * (CROTCH - y), np.hypot(x, y - CROTCH)))
    thick = .08 * np.sqrt(np.clip(edge, 0, .08) / .08)
    front = np.stack([x, y, thick], 1)
    vertices = np.concatenate([front, front * (1, 1, -1)]).astype("<f4")
    i = (np.arange(len(ys) - 1)[:, None] * len(xs) + np.arange(len(xs) - 1)).ravel()
    quads = np.stack([i, i + 1, i + len(xs) + 1, i + len(xs)], 1)
    quads = quads[edge[quads].max(1) > 0]
    front_faces = np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
    faces = np.concatenate([front_faces, front_faces[:, ::-1] + len(front)])
    normals = np.zeros_like(vertices); normals[:, 2] = np.where(np.arange(len(vertices)) < len(front), 1, -1)
    leg = np.clip((1.10 - vertices[:, 1]) / .15, 0, 1)
    joints = np.zeros((len(vertices), 4), "u1"); joints[:, 0] = PELVIS; joints[:, 1] = np.where(vertices[:, 0] < 0, *HIPS)
    weights = np.zeros((len(vertices), 4), "<f4"); weights[:, 0], weights[:, 1] = 1 - leg, leg
    attributes = {"POSITION": writer.add(vertices, 5126, "VEC3", 34962), "NORMAL": writer.add(normals, 5126, "VEC3", 34962),
                  "JOINTS_0": writer.add(joints, 5121, "VEC4", 34962), "WEIGHTS_0": writer.add(weights, 5126, "VEC4", 34962)}
    indices = writer.add(faces.astype("<u4").reshape(-1), 5125, "SCALAR", 34963)
    nodes = [{"name": f"bone_{joint:03d}"} for joint in range(127)]
    ibm = np.tile(np.eye(4), (127, 1, 1))
    for joint, place, offset in ((PELVIS, (0, 1, 0), (0, 1, 0)), (HIPS[0], (-.1, 1, 0), (-.1, 0, 0)), (HIPS[1], (.1, 1, 0), (.1, 0, 0)),
                                 (KNEES[0], (-.1, .6, 0), (0, -.4, 0)), (KNEES[1], (.1, .6, 0), (0, -.4, 0))):
        nodes[joint]["translation"] = [float(v) for v in offset]
        ibm[joint, :3, 3] = -np.array(place, float)
    nodes[PELVIS]["children"] = list(HIPS)
    for hip, knee in zip(HIPS, KNEES):
        nodes[hip]["children"] = [knee]
    nodes.append({"name": "mesh", "mesh": 0, "skin": 0})
    times = writer.add(np.array([0., 1.], "<f4"), 5126, "SCALAR")
    kick = writer.add(np.array([[0, 0, 0, 1], [0, 0, np.sin(np.radians(40)), np.cos(np.radians(40))]], "<f4"), 5126, "VEC4")
    document = {"asset": {"version": "2.0"}, "scene": 0, "nodes": nodes,
                "scenes": [{"nodes": [j for j in range(128) if j not in HIPS + KNEES]}],
                "meshes": [{"primitives": [{"attributes": attributes, "indices": indices}]}],
                "skins": [{"joints": list(range(127)), "inverseBindMatrices": writer.add(ibm.transpose(0, 2, 1).reshape(-1, 16).astype("<f4"), 5126, "MAT4")}],
                "animations": [{"samplers": [{"input": times, "output": kick}],
                                "channels": [{"sampler": 0, "target": {"node": HIPS[1], "path": "rotation"}}]}]}
    document.update(buffers=[{"byteLength": len(writer.binary)}], bufferViews=writer.views, accessors=writer.accessors)
    _write_glb(path, document, bytes(writer.binary))
    return faces


def _poses(path):
    return [evaluate_glb_scene(path, animation_index=0, time=time, compute_normals=False)[0].vertices for time in (0., 1.)]


def _worst_stretch(hold, kick, faces):
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    length = lambda v: np.linalg.norm(v[edges[:, 0]] - v[edges[:, 1]], axis=1)
    return (length(kick) / np.maximum(length(hold), 1e-3)).max()


@pytest.fixture
def trousers(tmp_path):
    faces = _write_trousers(tmp_path / "bound.glb")
    report = fix_crotch_weights(tmp_path / "bound.glb", tmp_path / "crotch.glb")
    return faces, report, _poses(tmp_path / "bound.glb"), _poses(tmp_path / "crotch.glb")


def test_a_kick_does_not_stretch_a_web_between_the_thighs(trousers):
    faces, _, bound, fixed = trousers
    before, after = _worst_stretch(*bound, faces), _worst_stretch(*fixed, faces)
    assert before > 20
    assert after < before / 3


def test_the_crotch_stays_under_the_pelvis_in_a_kick(trousers):
    _, _, bound, fixed = trousers
    crotch = np.linalg.norm(bound[0] - (0, CROTCH, 0), axis=1) < .008
    moved = lambda poses: np.linalg.norm(poses[1][crotch] - poses[0][crotch], axis=1).max()
    assert moved(bound) > .15
    assert moved(fixed) < .05


def test_the_hold_pose_and_the_rest_of_the_legs_stay(trousers):
    _, report, bound, fixed = trousers
    np.testing.assert_allclose(fixed[0], bound[0], atol=1e-5)
    far = (np.abs(bound[0][:, 0]) > .07) | (bound[0][:, 1] < CROTCH - .07)
    np.testing.assert_allclose(fixed[1][far], bound[1][far], atol=1e-5)
    assert report["legs_part_below_hips_mm"] == pytest.approx(130, abs=8)


def test_a_skirt_is_left_alone(tmp_path):
    _write_trousers(tmp_path / "bound.glb", parted=False)

    report = fix_crotch_weights(tmp_path / "bound.glb", tmp_path / "crotch.glb")

    assert report["changed_rows"] == 0
    np.testing.assert_array_equal(_poses(tmp_path / "crotch.glb")[1], _poses(tmp_path / "bound.glb")[1])
