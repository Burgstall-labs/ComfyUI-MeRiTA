import numpy as np

from mhr_binding.arm_weight_blend import blend_arm_weights
from mhr_binding.export import _write_glb
from mhr_binding.glb import read_accessor, read_glb
from mhr_binding.glb_scene import evaluate_glb_scene
from rig_fixture import _Writer

# MHR skin indices of one arm chain; the spine is outside it.
SPINE, CLAVICLE, ELBOW, WRIST, FINGER = 1, 38, 40, 42, 43
# The elbow rests bent, so the hold pose differs from the bind pose.
BEND = .3


def _quaternion(angle):
    return [0., 0., float(np.sin(angle / 2)), float(np.cos(angle / 2))]


def _tube(start, stop, radius):
    """An open tube along x at y=1 with 1 cm rings of 24 vertices."""
    xs = np.arange(start, stop + 1e-9, .01)
    angle = 2 * np.pi * np.arange(24) / 24
    vertices = np.array([[x, 1 + radius * np.cos(a), radius * np.sin(a)] for x in xs for a in angle], "<f4")
    faces = [[i * 24 + k, (i + 1) * 24 + k, i * 24 + (k + 1) % 24] for i in range(len(xs) - 1) for k in range(24)]
    faces += [[i * 24 + (k + 1) % 24, (i + 1) * 24 + k, (i + 1) * 24 + (k + 1) % 24] for i in range(len(xs) - 1) for k in range(24)]
    return vertices, np.asarray(faces, "<u4")


def _write(path, *, animated=False, mixed_boundary=False):
    """Spine-clavicle-elbow-wrist body tube with hard weights, plus a cuff primitive."""
    writer = _Writer()
    primitives = []
    body, body_faces = _tube(0., .6, .04)
    cuff, cuff_faces = _tube(.55, .6, .045)
    x = body[:, 0]
    dominant = np.select([x < .095, x < .295, x < .495], [SPINE, CLAVICLE, ELBOW], WRIST)
    for vertices, faces, joint in ((body, body_faces, dominant), (cuff, cuff_faces, np.full(len(cuff), WRIST))):
        normals = vertices * [0, 1, 1] - [0, 1, 0]
        normals = (normals / np.linalg.norm(normals, axis=1, keepdims=True)).astype("<f4")
        joints = np.zeros((len(vertices), 4), "u1"); joints[:, 0] = joint
        weights = np.zeros((len(vertices), 4), "<f4"); weights[:, 0] = 1
        if mixed_boundary and len(vertices) == len(body):
            transition = (x > .05) & (x < .15)
            arm = np.interp(x[transition], [.05, .085, .095, .105, .115, .15], [0., .1, .15, .85, .9, 1.])
            joints[transition, 0], joints[transition, 1] = SPINE, CLAVICLE
            weights[transition, 0], weights[transition, 1] = 1 - arm, arm
        primitives.append({"attributes": {"POSITION": writer.add(vertices, 5126, "VEC3", 34962),
                                          "NORMAL": writer.add(normals, 5126, "VEC3", 34962),
                                          "JOINTS_0": writer.add(joints, 5121, "VEC4", 34962),
                                          "WEIGHTS_0": writer.add(weights, 5126, "VEC4", 34962)},
                           "indices": writer.add(faces.reshape(-1), 5125, "SCALAR", 34963), "material": 0})
    nodes = [{"name": f"bone_{joint:03d}"} for joint in range(127)]
    chain = ((SPINE, [0., 1., 0.]), (CLAVICLE, [.1, 0., 0.]), (ELBOW, [.2, 0., 0.]), (WRIST, [.2, 0., 0.]), (FINGER, [.08, 0., 0.]))
    for (joint, translation), child in zip(chain, [joint for joint, _ in chain[1:]] + [None]):
        nodes[joint]["translation"] = translation
        if child is not None:
            nodes[joint]["children"] = [child]
    nodes[ELBOW]["rotation"] = _quaternion(BEND)
    ibm = np.tile(np.eye(4), (127, 1, 1))
    ibm[[SPINE, CLAVICLE, ELBOW, WRIST, FINGER], :3, 3] = -np.cumsum([translation for _, translation in chain], axis=0)
    roots = [joint for joint in range(127) if joint not in (CLAVICLE, ELBOW, WRIST, FINGER)]
    nodes.append({"name": "mesh", "mesh": 0, "skin": 0})
    document = {"asset": {"version": "2.0"}, "scene": 0, "nodes": nodes, "scenes": [{"nodes": roots + [127]}],
                "materials": [{"doubleSided": True}], "meshes": [{"primitives": primitives}],
                "skins": [{"joints": list(range(127)),
                           "inverseBindMatrices": writer.add(ibm.transpose(0, 2, 1).reshape(-1, 16).astype("<f4"), 5126, "MAT4")}]}
    if animated:
        times = writer.add(np.array([0., 1.], "<f4"), 5126, "SCALAR")
        bend = writer.add(np.array([_quaternion(BEND), _quaternion(BEND + .8)], "<f4"), 5126, "VEC4")
        document["animations"] = [{"samplers": [{"input": times, "output": bend}],
                                   "channels": [{"sampler": 0, "target": {"node": ELBOW, "path": "rotation"}}]}]
        nodes[ELBOW]["rotation"] = [0., 0., 0., 1.]
    document.update(buffers=[{"byteLength": len(writer.binary)}], bufferViews=writer.views, accessors=writer.accessors)
    _write_glb(path, document, bytes(writer.binary))


def _attributes(path):
    document, binary = read_glb(path)
    return [{key: read_accessor(document, binary, index) for key, index in primitive["attributes"].items()}
            for primitive in document["meshes"][0]["primitives"]]


def _max_stretch(path):
    document, binary = read_glb(path)
    faces = read_accessor(document, binary, document["meshes"][0]["primitives"][0]["indices"]).reshape(-1, 3)
    edges = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    hold, bent = (evaluate_glb_scene(path, animation_index=0, time=time, compute_normals=False)[0].vertices for time in (0., 1.))
    length = lambda points: np.linalg.norm(points[edges[:, 0]] - points[edges[:, 1]], axis=1)
    return float((length(bent) / length(hold)).max())


def test_arm_weight_blend_keeps_the_hold_pose_and_spreads_the_elbow_seam(tmp_path):
    rig, motion = tmp_path / "rig.glb", tmp_path / "motion.glb"
    _write(rig)
    _write(motion, animated=True)
    report = blend_arm_weights(rig, tmp_path / "rig_blend.glb")
    blend_arm_weights(motion, tmp_path / "motion_blend.glb")

    assert report["body_primitive"] == 0
    assert report["hard_edges_after"] < report["hard_edges_before"]
    before, after = _attributes(rig), _attributes(tmp_path / "rig_blend.glb")
    # The rigged T-pose rests in the pose the motion holds at t=0 (float32 keys).
    for left, right in zip(after, _attributes(tmp_path / "motion_blend.glb")):
        assert all(np.allclose(left[key], right[key], rtol=0, atol=1e-6) for key in left)
    assert all(np.array_equal(before[1][key], after[1][key]) for key in before[1])
    x = before[0]["POSITION"][:, 0]
    fixed = (x < .09) | (x > .535)
    assert all(np.array_equal(before[0][key][fixed], after[0][key][fixed]) for key in before[0])
    assert np.abs(after[0]["POSITION"] - before[0]["POSITION"]).max() > 1e-3

    hold_before = evaluate_glb_scene(rig, compute_normals=False)[0].vertices
    hold_after = evaluate_glb_scene(tmp_path / "rig_blend.glb", compute_normals=False)[0].vertices
    assert np.abs(hold_after - hold_before).max() < 1e-5
    assert _max_stretch(tmp_path / "motion_blend.glb") < _max_stretch(motion) - .1


def test_experimental_transition_blends_both_sides_of_torso_arm_boundary(tmp_path):
    source = tmp_path / "motion.glb"
    _write(source, animated=True, mixed_boundary=True)
    document, binary = read_glb(source)
    document['animations'][0]['channels'][0]['target']['node'] = CLAVICLE
    _write_glb(source, document, binary)
    legacy, candidate = tmp_path / 'legacy.glb', tmp_path / 'candidate.glb'
    blend_arm_weights(source, legacy)
    report = blend_arm_weights(source, candidate, mode='experimental_torso_transition')
    before, after = _attributes(source), _attributes(candidate)
    torso = before[0]['POSITION'][:, 0] < .095
    assert np.any(before[0]['WEIGHTS_0'][torso] != after[0]['WEIGHTS_0'][torso])
    assert all(np.array_equal(before[1][key], after[1][key]) for key in before[1])
    hold_before = evaluate_glb_scene(source, animation_index=0, time=0., compute_normals=False)[0].vertices
    hold_after = evaluate_glb_scene(candidate, animation_index=0, time=0., compute_normals=False)[0].vertices
    np.testing.assert_allclose(hold_before, hold_after, atol=1e-6, rtol=0)
    # The legacy solve can reduce stretch by warping pure interiors. This
    # candidate must improve the source while preserving those interiors.
    assert _max_stretch(candidate) < _max_stretch(source)
    assert report['mode'] == 'experimental_torso_transition'
    changed = np.any(before[0]['WEIGHTS_0'] != after[0]['WEIGHTS_0'], axis=1)
    original_arm = (before[0]['WEIGHTS_0'] * np.isin(before[0]['JOINTS_0'], [CLAVICLE, ELBOW, WRIST])).sum(1)
    pure = (original_arm <= .05) | (original_arm >= .95)
    assert all(np.array_equal(before[0][key][pure], after[0][key][pure]) for key in before[0])
    assert changed.sum() < len(changed) * .4
    far = before[0]['POSITION'][:, 0] > .3
    assert all(np.array_equal(before[0][key][far], after[0][key][far]) for key in before[0])
    assert report['anatomical_bounds']['opposite_side_graph_edges'] == 0


def test_unknown_blend_mode_rejected_before_reading(tmp_path):
    import pytest
    with pytest.raises(ValueError, match='unsupported'):
        blend_arm_weights(tmp_path / 'missing.glb', tmp_path / 'out.glb', mode='typo')


def test_accessors_shared_with_protected_primitive_are_rejected(tmp_path):
    import copy
    import pytest
    source = tmp_path / 'shared.glb'
    _write(source)
    document, binary = read_glb(source)
    document['meshes'][0]['primitives'].append(copy.deepcopy(document['meshes'][0]['primitives'][0]))
    _write_glb(source, document, binary)
    with pytest.raises(ValueError, match='shared with protected'):
        blend_arm_weights(source, tmp_path / 'out.glb', mode='experimental_torso_transition')


def test_bilateral_transition_cannot_transfer_opposite_arm_weights(tmp_path):
    import copy
    source = tmp_path / 'both.glb'
    _write(source, mixed_boundary=True)
    document, binary = read_glb(source)
    primitive = document['meshes'][0]['primitives'][0]
    writer = _Writer()
    writer.binary = bytearray(binary)
    writer.views, writer.accessors = document['bufferViews'], document['accessors']
    count = document['accessors'][primitive['attributes']['POSITION']]['count']
    for name, accessor in list(primitive['attributes'].items()):
        original = read_accessor(document, binary, accessor).copy()
        mirrored = original.copy()
        if name in {'POSITION', 'NORMAL'}:
            mirrored[:, 0] *= -1
        if name.startswith('JOINTS'):
            for a, b in ((CLAVICLE, 74), (ELBOW, 76), (WRIST, 78), (FINGER, 79)):
                mirrored[original == a] = b
        spec = document['accessors'][accessor]
        primitive['attributes'][name] = writer.add(np.concatenate((original, mirrored)), spec['componentType'], spec['type'], 34962)
    faces = read_accessor(document, binary, primitive['indices']).reshape(-1, 3)
    primitive['indices'] = writer.add(np.concatenate((faces, faces[:, ::-1] + count)).reshape(-1).astype('<u4'), 5125, 'SCALAR', 34963)
    for original, mirrored in ((CLAVICLE, 74), (ELBOW, 76), (WRIST, 78), (FINGER, 79)):
        node = copy.deepcopy(document['nodes'][original])
        node['name'] = f'bone_{mirrored:03d}'
        node['translation'][0] *= -1
        if 'children' in node:
            node['children'] = [{ELBOW: 76, WRIST: 78, FINGER: 79}[child] for child in node['children']]
        if 'rotation' in node:
            node['rotation'] = _quaternion(-BEND)
        document['nodes'][mirrored] = node
    document['nodes'][SPINE]['children'].append(74)
    document['scenes'][0]['nodes'] = [i for i in document['scenes'][0]['nodes'] if i not in (74, 76, 78, 79)]
    inverse = read_accessor(document, binary, document['skins'][0]['inverseBindMatrices']).reshape(-1, 4, 4).copy()
    for a, b in ((CLAVICLE, 74), (ELBOW, 76), (WRIST, 78), (FINGER, 79)):
        inverse[b] = inverse[a]
        inverse[b, 3, 0] *= -1
    document['skins'][0]['inverseBindMatrices'] = writer.add(inverse.reshape(-1, 16).astype('<f4'), 5126, 'MAT4')
    document['buffers'][0]['byteLength'] = len(writer.binary)
    _write_glb(source, document, bytes(writer.binary))
    output = tmp_path / 'out.glb'
    blend_arm_weights(source, output, mode='experimental_torso_transition')
    before, after = _attributes(source)[0], _attributes(output)[0]
    for positive, foreign in ((True, [74, 76, 78, 79]), (False, [CLAVICLE, ELBOW, WRIST, FINGER])):
        mask = before['POSITION'][:, 0] > .01 if positive else before['POSITION'][:, 0] < -.01
        assert not np.any(np.isin(after['JOINTS_0'][mask], foreign) & (after['WEIGHTS_0'][mask] > 0))
