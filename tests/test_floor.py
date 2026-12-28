import numpy as np
import trimesh

from mhr_binding.arm_clearance import _world
from mhr_binding.contact_ik import _tracks
from mhr_binding.export import _write_glb
from mhr_binding.floor import stand_on_floor
from mhr_binding.glb import read_accessor, read_glb
from rig_fixture import _Writer

FRAMES = 40


def _write(path, walk=None):
    """A foot 6 cm above zero that is lifted for a few frames, and a hand that hangs far lower. Node 0 holds the skeleton; ``walk`` moves it."""
    writer = _Writer()
    foot, hand = trimesh.creation.box((.1, .04, .2)), trimesh.creation.box((.05, .05, .05))
    foot.apply_translation((0, .08, 0))
    hand.apply_translation((.3, -.2, 0))
    mesh = trimesh.util.concatenate((foot, hand))
    joints = np.zeros((len(mesh.vertices), 4), "u1")
    joints[:, 0] = np.repeat((4, 42), (len(foot.vertices), len(hand.vertices)))
    weights = np.zeros((len(mesh.vertices), 4), "<f4")
    weights[:, 0] = 1
    attributes = {"POSITION": writer.add(mesh.vertices.astype("<f4"), 5126, "VEC3", 34962), "JOINTS_0": writer.add(joints, 5121, "VEC4", 34962),
                  "WEIGHTS_0": writer.add(weights, 5126, "VEC4", 34962)}
    indices = writer.add(mesh.faces.astype("<u4").reshape(-1), 5125, "SCALAR", 34963)
    place = np.tile((0, .1, 0), (FRAMES, 1)).astype("<f4")
    place[20:30, 1] = .4
    sampler = {"input": writer.add((np.arange(FRAMES) / 24).astype("<f4"), 5126, "SCALAR"), "output": writer.add(place, 5126, "VEC3")}
    samplers, channels = [sampler], [{"sampler": 0, "target": {"node": 5, "path": "translation"}}]
    if walk is not None:
        samplers.append({"input": sampler["input"], "output": writer.add(walk.astype("<f4"), 5126, "VEC3")})
        writer.accessors[-1].update(min=walk.min(0).tolist(), max=walk.max(0).tolist())
        channels.append({"sampler": 1, "target": {"node": 0, "path": "translation"}})
    nodes = [{"name": "track", "children": list(range(1, 128))}] + [{"name": f"bone_{j:03d}"} for j in range(127)] + [{"mesh": 0, "skin": 0}]
    ibm = np.tile(np.eye(4), (127, 1, 1))
    ibm[4, 1, 3] = -.1
    document = {"asset": {"version": "2.0"}, "scene": 0, "nodes": nodes, "scenes": [{"nodes": [0, 128]}],
                "meshes": [{"primitives": [{"attributes": attributes, "indices": indices}]}],
                "skins": [{"joints": list(range(1, 128)), "inverseBindMatrices": writer.add(ibm.transpose(0, 2, 1).reshape(-1, 16).astype("<f4"), 5126, "MAT4")}],
                "animations": [{"samplers": samplers, "channels": channels}]}
    document.update(buffers=[{"byteLength": len(writer.binary)}], bufferViews=writer.views, accessors=writer.accessors)
    _write_glb(path, document, bytes(writer.binary))


def test_the_planted_foot_ends_on_the_floor(tmp_path):
    """the rig keeps its pelvis at the height of its standard body: with shorter legs the character hovered over the ground"""
    _write(tmp_path / "in.glb")
    report = stand_on_floor(tmp_path / "in.glb", tmp_path / "out.glb")
    assert report == {"status": "accepted", "lowered_m": 0.06}  # the sole, not the hand below it and not the lifted frames
    (old, old_binary), (new, new_binary) = read_glb(tmp_path / "in.glb"), read_glb(tmp_path / "out.glb")
    assert bytes(old_binary) == bytes(new_binary) and new["animations"] == old["animations"]
    raw = bytearray((tmp_path / "out.glb").read_bytes())
    _, local_t, local_r, parent, _ = _tracks(raw, new, len(raw) - len(new_binary))
    _, pos = _world(local_t, local_r, parent, np.ones((len(new["nodes"]), 3)))
    np.testing.assert_allclose(pos[[0, 25], 5, 1], [.04, .34], atol=1e-6)  # the whole skeleton moved by the same amount


def test_a_character_that_travels_ends_on_the_floor_too(tmp_path):
    """the animated place of the skeleton overrides the fixed one of its node, so moving only the node changed nothing"""
    walk = np.c_[np.linspace(0, 1, FRAMES), np.full(FRAMES, .02), np.zeros(FRAMES)]
    _write(tmp_path / "in.glb", walk)
    assert stand_on_floor(tmp_path / "in.glb", tmp_path / "out.glb") == {"status": "accepted", "lowered_m": 0.08}
    assert stand_on_floor(tmp_path / "out.glb", tmp_path / "again.glb")["lowered_m"] == 0
    document, binary = read_glb(tmp_path / "out.glb")
    place = document["animations"][0]["samplers"][1]["output"]
    np.testing.assert_allclose(read_accessor(document, binary, place), walk - (0, .08, 0), atol=1e-6)
    np.testing.assert_allclose((document["accessors"][place]["min"], document["accessors"][place]["max"]), ((0, -.06, 0), (1, -.06, 0)), atol=1e-6)
