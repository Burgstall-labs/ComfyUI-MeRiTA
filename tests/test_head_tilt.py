"""The character holds its head as the actor does, whatever the body estimator guessed for the two."""
import importlib
import logging

import numpy as np
import pytest
from scipy.spatial.transform import Rotation as Rn

pytest.importorskip("cv2")
turn = lambda *yaw_pitch_roll: Rn.from_euler("YXZ", yaw_pitch_roll, degrees=True)
FRAMES, START = 30, 6
CHEST, NECK, HEAD, JAW = 1, 2, 3, 4


def part(merita, name):
    return importlib.import_module(f"{merita.__name__}.moving_head.{name}")


@pytest.fixture
def tilt(merita):
    return part(merita, "head_tilt")


def world(edit, path):
    """(turn of every joint against the bind pose, place of every joint) per frame"""
    d, b = edit.load(str(path))
    parent = {c: i for i, n in enumerate(d["nodes"]) for c in n.get("children", [])}
    moved = {c["target"]["node"]: edit.accessor(d, b, d["animations"][0]["samplers"][c["sampler"]]["output"]) for c in d["animations"][0]["channels"]}
    joints = d["skins"][0]["joints"]
    inverse = edit.accessor(d, b, d["skins"][0]["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)[:, :3, :3]
    turns, places = np.zeros((FRAMES, len(joints), 3, 3)), np.zeros((FRAMES, len(joints), 3))
    for t in range(FRAMES):
        done = {}
        for i, j in enumerate(joints):  # parents come first
            R, p = done[parent[j]] if parent.get(j) in done else (np.eye(3), np.zeros(3))
            n = d["nodes"][j]
            q = moved[j][t] if j in moved else n.get("rotation", [0, 0, 0, 1])
            done[j] = R @ Rn.from_quat(q).as_matrix(), p + R @ np.array(n.get("translation", [0, 0, 0]))
            turns[t, i], places[t, i] = done[j][0] @ inverse[i], done[j][1]
    return turns, places


@pytest.fixture
def figure(merita, tmp_path):
    """a stick figure with bones that are turned in the bind pose, and a nodding, turning animation; returns (file, turn of the face in the bind pose)"""
    edit = part(merita, "glb_edit")
    bind = [turn(0, 0, 0), turn(20, 10, 0), turn(0, -30, 5), turn(10, 40, 0), turn(0, 80, 0)]
    place = np.array([[0, 1.0, 0], [0, 1.3, 0], [0, 1.5, 0], [0, 1.6, 0.01], [0, 1.6, 0.05]])
    nodes, inverse = [], []
    for j in range(5):
        up = bind[j - 1] if j else Rn.identity()
        local = up.inv().apply(place[j] - (place[j - 1] if j else 0))
        nodes.append({"translation": local.tolist(), "rotation": (up.inv() * bind[j]).as_quat().tolist(), **({"children": [j + 1]} if j < 4 else {})})
        m = np.eye(4)
        m[:3, :3], m[:3, 3] = bind[j].as_matrix().T, -bind[j].as_matrix().T @ place[j]
        inverse.append(m.T)
    w = edit.Writer({"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0, 5]}], "nodes": nodes + [{"mesh": 0, "skin": 0}], "accessors": [], "bufferViews": [], "buffers": [{"byteLength": 0}]}, bytearray())
    points = np.array([[0, 1.0, 0], [0, 1.3, 0], [0, 1.5, 0.05], [0.05, 1.75, 0], [-0.05, 1.75, 0], [0, 1.78, 0.05]], "<f4")
    joints = np.zeros((6, 4), "u1")
    joints[:, 0] = [0, CHEST, NECK, HEAD, HEAD, HEAD]
    w.d["meshes"] = [{"primitives": [{"attributes": {
        "POSITION": w.accessor(points, "VEC3", mm=True), "JOINTS_0": w.accessor(joints, "VEC4"), "WEIGHTS_0": w.accessor(np.eye(4, dtype="<f4")[np.zeros(6, int)], "VEC4")},
        "indices": w.accessor(np.array([0, 1, 2, 3, 4, 5], "<u2"), "SCALAR")}]}]
    w.d["skins"] = [{"joints": list(range(5)), "inverseBindMatrices": w.accessor(np.array(inverse, "<f4").reshape(-1, 16), "MAT4")}]
    t = np.arange(FRAMES)
    moves = {CHEST: turn(0, 0, 0), NECK: turn(5, 5, 0), HEAD: turn(12, 9, 3)}
    clock = w.accessor((t / 24).astype("<f4"), "SCALAR", mm=True)
    samplers, channels = [], []
    for j, most in moves.items():
        q = np.array([(Rn.from_quat(nodes[j]["rotation"]) * Rn.from_rotvec(most.as_rotvec() * np.sin(k / 5))).as_quat() for k in t], "<f4")
        channels.append({"sampler": len(samplers), "target": {"node": j, "path": "rotation"}})
        samplers.append({"input": clock, "output": w.accessor(q, "VEC4"), "interpolation": "LINEAR"})
    w.d["animations"] = [{"samplers": samplers, "channels": channels}]
    w.save(str(tmp_path / "a.glb"))
    return tmp_path / "a.glb", turn(0, -9, 1).as_matrix()


def actor(edit, path, face, error, noise=0.0):
    """head of the actor in the camera, when the head of the character is off by `error` through the whole clip"""
    turns = world(edit, path)[0][START:, HEAD]
    rng = np.random.default_rng(0)
    return np.array([(Rn.from_matrix(a @ face) * error * turn(*rng.normal(0, 1, 3) * noise)).as_rotvec() for a in turns])


def angles(turns, face, wanted):
    return np.array([(Rn.from_matrix(a @ face).inv() * Rn.from_rotvec(w)).magnitude() for a, w in zip(turns, wanted)]) * 180 / np.pi


def test_the_head_is_held_as_the_actor_holds_it(merita, tilt, figure, tmp_path):
    edit, (path, face) = part(merita, "glb_edit"), figure
    seen = actor(edit, path, face, turn(0, 11, -3))
    before, places = world(edit, path)
    assert angles(before[START:, HEAD], face, seen).min() > 10
    report = tilt.hold_head(str(path), str(tmp_path / "b.glb"), face, seen, START)
    after, moved = world(edit, tmp_path / "b.glb")
    assert np.allclose(angles(after[START:, HEAD], face, seen), 0, atol=0.1)
    assert report["head_tilt_corrected_deg"] == {"forward": 11.0, "sideways": -3.0}
    change = lambda j: np.array([Rn.from_matrix(a.T @ b).magnitude() for a, b in zip(before[:, j], after[:, j])]) * 180 / np.pi
    total = change(HEAD)
    assert np.allclose(total, total[0], atol=0.05), "one turn for the whole animation, also on the way from the rest pose"
    assert np.allclose(change(NECK), total / 2, atol=0.05) and np.allclose(change(JAW), total, atol=0.05), "the neck bends along, what hangs on the head follows it"
    assert np.allclose(change(CHEST), 0, atol=0.01) and np.allclose(moved[:, : NECK + 1], places[:, : NECK + 1], atol=1e-6)
    assert np.allclose(np.linalg.norm(moved[:, HEAD] - moved[:, NECK], axis=1), np.linalg.norm(places[:, HEAD] - places[:, NECK], axis=1), atol=1e-6)


def test_a_small_lean_of_the_body_is_the_guess_of_the_estimator_and_not_the_camera(merita, tilt, figure, tmp_path):
    """3 to 6 degrees were measured on clips filmed from a level camera"""
    edit, (path, face) = part(merita, "glb_edit"), figure
    report = tilt.hold_head(str(path), str(tmp_path / "b.glb"), face, actor(edit, path, face, turn(0, 5, 0)), START, turn(0, -6, 1).as_matrix())
    assert report["head_tilt_corrected_deg"] == {"forward": 5.0, "sideways": 0.0}


def test_a_camera_that_looks_down_steeply_does_not_bow_the_head(merita, tilt, figure, tmp_path):
    edit, (path, face) = part(merita, "glb_edit"), figure
    camera = turn(0, -30, 0)  # levels the motion
    seen = np.array([(camera.inv() * Rn.from_rotvec(v)).as_rotvec() for v in actor(edit, path, face, turn(0, 5, 0))])
    report = tilt.hold_head(str(path), str(tmp_path / "b.glb"), face, seen, START, camera.as_matrix())
    assert abs(report["head_tilt_corrected_deg"]["forward"] - 5) < tilt.LEAN + 0.5


def test_turning_aside_is_left_to_the_body(merita, tilt, figure, tmp_path):
    """a close-up may be filmed from another side than the motion video"""
    edit, (path, face) = part(merita, "glb_edit"), figure
    report = tilt.hold_head(str(path), str(tmp_path / "b.glb"), face, actor(edit, path, face, turn(9, 0, 0)), START)
    assert report["head_tilt_corrected_deg"] == {"forward": 0.0, "sideways": 0.0}


def test_frames_without_a_face_and_from_the_side_do_not_count(merita, tilt, figure, tmp_path):
    edit, (path, face) = part(merita, "glb_edit"), figure
    seen = actor(edit, path, face, turn(0, 6, 0))
    seen[3:8] = np.nan
    seen[10:14] = turn(85, -40, 0).as_rotvec()
    assert tilt.hold_head(str(path), str(tmp_path / "b.glb"), face, seen, START)["head_tilt_corrected_deg"]["forward"] == 6.0


@pytest.mark.parametrize("error, noise, why", [(turn(0, 35, 0), 0, "35"), (turn(0, 5, 0), 14, "steady")])
def test_a_head_that_cannot_be_compared_is_left_as_it_is(merita, tilt, figure, tmp_path, caplog, error, noise, why):
    edit, (path, face) = part(merita, "glb_edit"), figure
    with caplog.at_level(logging.WARNING):
        report = tilt.hold_head(str(path), str(tmp_path / "b.glb"), face, actor(edit, path, face, error, noise), START)
    assert report["head_tilt_corrected_deg"] is None and why in report["head_tilt_left"] and "tilt of the head" in caplog.text
    assert np.allclose(world(edit, tmp_path / "b.glb")[0], world(edit, path)[0])


def test_the_turn_of_a_head_is_read_from_its_landmarks(tilt):
    rng = np.random.default_rng(1)
    points = rng.normal(size=(200, 3))
    points = points / np.linalg.norm(points, axis=1, keepdims=True) * [0.07, 0.1, 0.09]
    normals = points / [0.07**2, 0.1**2, 0.09**2]
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    wanted = [turn(0, 20, 0), turn(-35, -12, 5), turn(50, 8, -10)]
    xy = []
    for r in wanted:
        y = r.apply(points - points.mean(0))
        k = 900 / (1 - y[:, 2] / 3.5)
        xy.append(np.stack((300 + y[:, 0] * k, 200 - y[:, 1] * k), 1))
        xy[-1][r.apply(normals)[:, 2] < 0] += 15  # guesses about what the camera does not see
    got = tilt.head_turns(np.array(xy), np.ones((3, 200)), points, normals)
    assert max((Rn.from_rotvec(g).inv() * w).magnitude() for g, w in zip(got, wanted)) < np.radians(0.5)


def test_the_file_tells_how_the_motion_was_levelled(merita, tilt, figure):
    """the body steps and the face step only share the file"""
    pipeline, path = part(merita, "pipeline"), figure[0]
    assert pipeline.motion_level(path) is None
    camera = turn(0, 14, 2).as_matrix()
    level = importlib.import_module(f"{merita.__name__}.mhr_binding.level_pose")
    assert level.LEVEL_KEY == tilt.LEVEL_KEY
    merita.animate_nodes.mark_motion_start(path, START, None, camera.ravel().tolist())
    assert np.allclose(pipeline.motion_level(path), camera)


def test_the_new_face_is_built_into_the_corrected_animation(merita, tilt, figure, tmp_path, monkeypatch):
    edit, pipeline, (path, face) = part(merita, "glb_edit"), part(merita, "pipeline"), figure
    head = tmp_path / "head"
    head.mkdir()
    path.rename(head / "bent_hair.glb")
    np.savez(head / "bent.npz", R=face)
    seen = actor(edit, head / "bent_hair.glb", face, turn(0, 8, 0))
    merita.animate_nodes.mark_motion_start(head / "bent_hair.glb", START)
    used = []
    monkeypatch.setattr(pipeline, "head_mesh", lambda source, build: used.append(source))
    monkeypatch.setattr(pipeline, "pull_to_photo", lambda *a: None)
    monkeypatch.setattr(pipeline, "grin", lambda models: np.zeros(383, np.float32))
    monkeypatch.setattr(pipeline, "build_face", lambda source, *a, **k: used.append(source))
    class Enough(Exception): pass
    def export(source, *a):
        used.append(source)
        assert angles(world(edit, source)[0][START:, HEAD], face, seen).max() < 0.1
        raise Enough
    monkeypatch.setattr(pipeline, "export_face", export)
    motion = {"expression": np.zeros((len(seen), 383)), "gaze": np.zeros((len(seen), 2, 3)), "head": seen}
    with pytest.raises(Enough):
        pipeline.make_face(head, tmp_path / "work", motion, {}, {}, "models", tmp_path / "out.glb")
    assert len(set(used)) == 1 and len(used) == 3
