import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

from mhr_binding.arm_clearance import ARMS, _Body, apply_arm_clearance
from mhr_binding.export import _write_glb
from mhr_binding.glb import read_accessor, read_glb, read_glb_bytes
from mhr_binding.glb_scene import evaluate_glb_scene
from mhr_binding.hand_touch import FAR_MM
from rig_fixture import _Writer

TORSO, RADIUS, FRAMES = 1, .16, 24


def _write(path, drop, hand=1., touch=None, cock=0):
    """A round torso (a dense mesh, like real characters) with two arms straight out. The left arm is lowered by ``drop`` degrees and comes back up, the right one stays.
    ``hand``: scale of the hand joints, taken back by their bind matrices. ``touch``: what the estimator saw the hands touch, as Bind Character notes it.
    ``cock``: degrees the left hand is bent away from the torso at its wrist. Joint 43 is a knuckle of that hand"""
    writer = _Writer()
    parts, owners = [trimesh.creation.capsule(height=.5, radius=RADIUS, count=[48, 48]).subdivide_to_size(.007)], []
    parts[0].apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0]))
    parts[0].apply_translation([0, 1.15 - parts[0].bounds.mean(0)[1], 0])
    owners.append(np.full(len(parts[0].vertices), TORSO))
    nodes, ibm = [{"name": f"bone_{j:03d}"} for j in range(127)], np.tile(np.eye(4), (127, 1, 1))
    nodes[TORSO]["translation"], ibm[TORSO, :3, 3] = [0., 1.15, 0.], [0., -1.15, 0.]
    nodes[TORSO]["children"] = [c["clavicle"] for c in ARMS.values()]
    for sign, c in zip((-1, 1), ARMS.values()):
        # every arm joint has its local z along world z, the axis the arm is lowered about
        chain = {"clavicle": .05, "shoulder": .18, "elbow": .43, "twist": .55, "wrist": .67}
        before = None
        for name, x in chain.items():
            nodes[c[name]]["translation"] = [sign * (x - (chain[before] if before else 0)), 0. if before else .2, 0.]
            ibm[c[name], :3, 3] = [-sign * x, -1.35, 0.]
            if before:
                nodes[c[before]]["children"] = [c[name]]
            before = name
        nodes[c["wrist"]]["scale"] = [hand] * 3
        ibm[c["wrist"], :3] /= hand
        if sign < 0:
            nodes[c["wrist"]]["children"], nodes[43]["translation"], ibm[43, :3, 3] = [43], [sign * .08, 0., 0.], [-sign * .75, -1.35, 0.]
        arm = trimesh.creation.cylinder(radius=.035, segment=[[sign * .18, 1.35, 0], [sign * .78, 1.35, 0]], sections=24).subdivide_to_size(.007)
        parts.append(arm)
        x = np.abs(arm.vertices[:, 0])
        owners.append(np.select([x < .43, x < .67], [c["shoulder"], c["elbow"]], c["wrist"]))
    mesh = trimesh.util.concatenate(parts)
    joints = np.zeros((len(mesh.vertices), 4), "u1"); joints[:, 0] = np.concatenate(owners)
    weights = np.zeros((len(mesh.vertices), 4), "<f4"); weights[:, 0] = 1
    attributes = {"POSITION": writer.add(mesh.vertices.astype("<f4"), 5126, "VEC3", 34962), "NORMAL": writer.add(mesh.vertex_normals.astype("<f4"), 5126, "VEC3", 34962),
                  "JOINTS_0": writer.add(joints, 5121, "VEC4", 34962), "WEIGHTS_0": writer.add(weights, 5126, "VEC4", 34962)}
    indices = writer.add(mesh.faces.astype("<u4").reshape(-1), 5125, "SCALAR", 34963)
    times = writer.add((np.arange(FRAMES) / 24).astype("<f4"), 5126, "SCALAR")
    angle = np.radians(drop) * np.sin(np.pi * np.arange(FRAMES) / (FRAMES - 1))
    samplers, channels = [], []
    for side, c in ARMS.items():
        for name in ("shoulder", "elbow", "wrist"):
            turn = angle * (side == "left" and name == "shoulder") + (-.1 if side == "left" else .1) * (name == "elbow") - np.radians(cock) * (side == "left" and name == "wrist")
            samplers.append({"input": times, "output": writer.add(Rotation.from_euler("z", turn[:, None] if np.ndim(turn) else np.full((FRAMES, 1), turn)).as_quat().astype("<f4"), 5126, "VEC4")})
            channels.append({"sampler": len(samplers) - 1, "target": {"node": c[name], "path": "rotation"}})
    children = {j for n in nodes for j in n.get("children", [])}
    nodes.append({"name": "mesh", "mesh": 0, "skin": 0})
    document = {"asset": {"version": "2.0"}, "scene": 0, "nodes": nodes, "scenes": [{"nodes": [j for j in range(128) if j not in children]}], "materials": [{}],
                "meshes": [{"primitives": [{"attributes": attributes, "indices": indices, "material": 0}]}],
                "skins": [{"joints": list(range(127)), "inverseBindMatrices": writer.add(ibm.transpose(0, 2, 1).reshape(-1, 16).astype("<f4"), 5126, "MAT4")}],
                "animations": [{"samplers": samplers, "channels": channels, **({"extras": {"merita_hand_touch": touch}} if touch else {})}]}
    document.update(buffers=[{"byteLength": len(writer.binary)}], bufferViews=writer.views, accessors=writer.accessors)
    _write_glb(path, document, bytes(writer.binary))
    return np.concatenate(owners)


def _forearm_depth(path, owners):
    """Deepest left forearm or hand point inside the torso, per frame."""
    depth = []
    for f in range(FRAMES):
        points = evaluate_glb_scene(path, animation_index=0, time=f / 24, compute_normals=False)[0].vertices[np.isin(owners, (ARMS["left"]["elbow"], ARMS["left"]["wrist"]))]
        axis = np.array([0, 1.15, 0]) + np.clip(points[:, 1:2] - 1.15, -.25, .25) * [[0, 1, 0]]
        depth.append(max(0., (RADIUS - np.linalg.norm(points - axis, axis=1)).max()))
    return np.array(depth)


def _rotation(source, node):
    document, binary = source
    a = document["animations"][0]
    return next(read_accessor(document, binary, a["samplers"][c["sampler"]]["output"]) for c in a["channels"] if c["target"]["node"] == node)


def test_an_arm_inside_the_body_is_turned_out_and_the_other_arm_is_untouched(tmp_path):
    owners = _write(tmp_path / "in.glb", 100)
    data, report = apply_arm_clearance((tmp_path / "in.glb").read_bytes())
    (tmp_path / "out.glb").write_bytes(data)
    before, after = (_forearm_depth(tmp_path / name, owners) for name in ("in.glb", "out.glb"))
    assert before.max() > .05 and after.max() < .012
    assert report["left"]["corrected_frames"] > 0 and report["right"]["corrected_frames"] == 0
    old, new = read_glb(tmp_path / "in.glb"), read_glb_bytes(data)
    for name in ("shoulder", "elbow"):
        assert (_rotation(old, ARMS["right"][name]) == _rotation(new, ARMS["right"][name])).all()
    turn = (Rotation.from_quat(_rotation(new, ARMS["left"]["shoulder"])) * Rotation.from_quat(_rotation(old, ARMS["left"]["shoulder"])).inv()).as_rotvec()
    assert np.abs(np.diff(turn, 2, axis=0)).max() < np.radians(4)  # no jump into or out of the correction


def test_a_scaled_hand_joint_changes_nothing(tmp_path):
    """the hands of the character are fitted with a scale on their joint"""
    found = []
    for hand in (1., 1.25):
        _write(tmp_path / "in.glb", 100, hand)
        found.append(_rotation(read_glb_bytes(apply_arm_clearance((tmp_path / "in.glb").read_bytes())[0]), ARMS["left"]["shoulder"]))
    assert np.abs(found[0] - found[1]).max() < 1e-3


def test_a_body_that_is_open_at_the_hem_is_still_solid():
    """air that comes in through a gap once made the whole body hollow, and the arms were left inside it"""
    box = trimesh.creation.box((.3, .5, .2)).subdivide_to_size(.007)
    box.update_faces(np.abs(box.triangles_center[:, 1]) > .015)  # a slit of 3 cm all the way round
    box.remove_unreferenced_vertices()
    body = _Body(box.vertices, box.faces, np.zeros(len(box.vertices)))
    depth = body(np.array([[0., 0., 0.], [0., .1, 0.], [.17, 0., 0.]]))[0]
    assert depth[0] < -.06 and depth[1] < -.08 and depth[2] > .01


def test_a_motion_without_contact_keeps_every_byte(tmp_path):
    _write(tmp_path / "in.glb", 45)
    source = (tmp_path / "in.glb").read_bytes()
    data, report = apply_arm_clearance(source)
    assert data == source and report["left"]["corrected_frames"] == 0


def _wrist_gap(data, side="left"):
    """Distance of the wrist joint to the surface of the torso, per frame."""
    document, binary = read_glb_bytes(data)
    c, gap = ARMS[side], []
    turns = {name: Rotation.from_quat(_rotation((document, binary), c[name])) for name in ("shoulder", "elbow")}
    place = lambda name: np.array(document["nodes"][c[name]]["translation"])
    for f in range(FRAMES):
        elbow = place("clavicle") + [0, 1.15, 0] + place("shoulder") + turns["shoulder"][f].apply(place("elbow"))
        wrist = elbow + (turns["shoulder"][f] * turns["elbow"][f]).apply(place("twist") + place("wrist"))
        gap.append(np.linalg.norm(wrist - [0, np.clip(wrist[1], .9, 1.4), 0]) - RADIUS)
    return np.array(gap)


def test_a_hand_that_lay_on_the_body_of_the_estimator_lies_on_the_character(tmp_path):
    """the character is thinner there than the body the motion was fitted with: the hand on the hip hovered in front of it"""
    wrist = ARMS["left"]["wrist"]
    seen = [[0] if 8 <= f < 16 else [FAR_MM] for f in range(FRAMES)]  # mm from the wrist joint to the estimator's body
    _write(tmp_path / "in.glb", 85, touch={"left": {"joints": [wrist], "mm": seen}})
    source = (tmp_path / "in.glb").read_bytes()
    data, report = apply_arm_clearance(source)
    before, after = _wrist_gap(source), _wrist_gap(data)
    assert before[8:16].min() > .05  # the wrist hovers in the air
    assert after[9:15].max() < .035 + .015 and after[8:16].max() < .035 + .02 and after[8:16].min() > .035 - .01  # now its skin (3.5 cm from the joint) lies on the torso
    assert np.abs(after[[0, -1]] - before[[0, -1]]).max() < .01  # where nothing was touched the arm stays
    assert report["left"]["hand_touch"]["frames"] == 8 and report["left"]["hand_touch"]["miss_mm"]["after"] < 10 < report["left"]["hand_touch"]["miss_mm"]["before"]
    old, new = read_glb_bytes(source), read_glb_bytes(data)
    assert (_rotation(old, ARMS["right"]["shoulder"]) == _rotation(new, ARMS["right"]["shoulder"])).all()
    turn = (Rotation.from_quat(_rotation(new, ARMS["left"]["shoulder"])) * Rotation.from_quat(_rotation(old, ARMS["left"]["shoulder"])).inv()).as_rotvec()
    assert np.abs(np.diff(turn, 2, axis=0)).max() < np.radians(4)  # the hand is laid on the body and taken off it without a jump


def _hand_gaps(data):
    """Distance of the left wrist and knuckle to the surface of the torso, per frame."""
    document, binary = read_glb_bytes(data)
    c = ARMS["left"]
    turns = {name: Rotation.from_quat(_rotation((document, binary), c[name])) for name in ("shoulder", "elbow", "wrist")}
    place = lambda j: np.array(document["nodes"][j]["translation"])
    gaps = []
    for f in range(FRAMES):
        shoulder, forearm = turns["shoulder"][f], turns["shoulder"][f] * turns["elbow"][f]
        wrist = place(c["clavicle"]) + [0, 1.15, 0] + place(c["shoulder"]) + shoulder.apply(place(c["elbow"])) + forearm.apply(place(c["twist"]) + place(c["wrist"]))
        knuckle = wrist + (forearm * turns["wrist"][f]).apply(place(43))
        gaps.append([np.linalg.norm(p - [0, np.clip(p[1], .9, 1.4), 0]) - RADIUS for p in (wrist, knuckle)])
    return np.array(gaps)


def test_the_wrist_turns_the_hand_and_one_touching_joint_places_all_of_it(tmp_path):
    """the fingers of the hand on the hip stood off like a shelf: shoulder and elbow cannot turn the hand"""
    joints = [ARMS["left"]["wrist"], 43]
    seen = [[FAR_MM, 0] if 8 <= f < 16 else [FAR_MM] * 2 for f in range(FRAMES)]  # fingers on the body, the wrist clear of it
    _write(tmp_path / "in.glb", 80, touch={"left": {"joints": joints, "mm": seen}}, cock=45)
    source = (tmp_path / "in.glb").read_bytes()
    data, report = apply_arm_clearance(source)
    before, after = _hand_gaps(source)[9:15], _hand_gaps(data)[9:15]
    assert before[:, 1].min() > .2
    assert np.abs(after[:, 0] - .065).max() < .02 and after[:, 1].max() < .07  # the wrist about as far out as noted, the knuckle (skin 3.5 cm from it) by the torso
    assert report["left"]["max_wrist_turn_deg"] > 10


def test_touch_notes_of_another_clip_length_are_not_used(tmp_path):
    wrist = ARMS["left"]["wrist"]
    _write(tmp_path / "in.glb", 85, touch={"left": {"joints": [wrist], "mm": [[0]] * (FRAMES - 1)}})
    source = (tmp_path / "in.glb").read_bytes()
    assert apply_arm_clearance(source)[0] == source


def test_the_motion_gets_the_bone_lengths_of_the_character(merita):
    import sys
    import torch
    level_pose = sys.modules[f"{merita.__name__}.mhr_binding.level_pose"]

    class Head:
        scale_mean = torch.zeros(1)

        def mhr_forward(self, *, global_rot, body_pose_params, **_):
            """Stand-in rig: the legs get longer with the last proportion value."""
            points = torch.zeros(1, 80, 3)
            points[0, list(level_pose.ANKLES), 1] = -1 - body_pose_params[0, 129]
            points[0, 0, 1] = .5
            return points.clone(), points, points[:, :5].clone(), torch.cat([torch.zeros(1, 6), body_pose_params], 1), torch.eye(3)[None, None]

    def person(value):
        pose = np.arange(133, dtype=np.float32) / 100
        pose[level_pose.PROPORTIONS] = value
        keypoints = np.zeros((70, 3), np.float32); keypoints[list(level_pose.ANKLES), 1] = 1 + value
        return {"global_rot": np.zeros(3), "body_pose_params": pose, "hand_pose_params": np.zeros(2), "scale_params": np.zeros(2), "shape_params": np.zeros(2), "expr_params": np.zeros(2),
                "pred_keypoints_3d": keypoints, "pred_keypoints_2d": np.zeros((70, 2)), "pred_cam_t": np.array([0, 0, 3.]), "focal_length": 1000.}

    motion, rest = {"frames": [[person(.2)], [person(.3)], []]}, {"frames": [[person(-.1)]]}
    inner = type("Inner", (), {"head_pose": Head()})
    result = level_pose.use_rest_proportions(inner, motion, rest)
    for before, after in zip(motion["frames"][:2], result["frames"]):
        before, after = before[0], after[0]
        np.testing.assert_allclose(after["body_pose_params"][level_pose.PROPORTIONS], -.1)
        np.testing.assert_allclose(after["mhr_model_params"][130:136], -.1, atol=1e-6)
        np.testing.assert_array_equal(np.delete(after["body_pose_params"], range(124, 130)), np.delete(before["body_pose_params"], range(124, 130)))
        np.testing.assert_allclose(level_pose._ankle(after), level_pose._ankle(before), atol=1e-6)  # the feet stay where the camera saw them
    assert motion["frames"][0][0]["body_pose_params"][124] == np.float32(.2) and result["frames"][2] == []


def test_a_joint_farther_away_than_was_measured_is_not_pulled_to_the_body(tmp_path):
    """hands beside the head, the thumbs on it: "60 mm or more" of the other joints was read as 60 mm, and both hands came before the mouth"""
    wrist, gaps = ARMS["left"]["wrist"], {}
    for name, joints, mm in (("alone", [43], [0]), ("with the wrist", [wrist, 43], [FAR_MM, 0])):
        seen = [mm if 8 <= f < 16 else [FAR_MM] * len(mm) for f in range(FRAMES)]
        _write(tmp_path / "in.glb", 70, touch={"left": {"joints": joints, "mm": seen}}, cock=-60)
        gaps[name] = _hand_gaps(apply_arm_clearance((tmp_path / "in.glb").read_bytes())[0])[9:15]
    assert gaps["alone"][:, 0].min() > .08  # the wrist stands well off the body when only the knuckle is known
    assert np.abs(gaps["with the wrist"] - gaps["alone"]).max() < .01
