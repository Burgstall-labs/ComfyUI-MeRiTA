import io

import numpy as np
from PIL import Image

from mhr_binding.export import _write_glb
from mhr_binding.glb_scene import evaluate_glb_scene
from mhr_binding.hem_weight_fix import _hem_height, around, fix_hem_weights
from rig_fixture import _Writer


def _waist(hem):
    angle, y = np.meshgrid(np.linspace(-np.pi, np.pi, 180, endpoint=False), np.arange(-.15, .12, .002))
    rel = np.stack([.15 * np.sin(angle).ravel(), y.ravel(), .15 * np.cos(angle).ravel()], 1)
    return rel, rel[:, 1] > hem(angle.ravel())


def test_colour_boundary_follows_a_tilted_hem():
    rel, shirt = _waist(lambda a: -.04 + .02 * np.cos(a))  # lower at the front, as on maroon
    rgb = np.where(shirt[:, None], [.55, .1, .15], [.75, .65, .5])
    hem = _hem_height(rel, rgb)
    centre = np.radians(np.arange(36) * 10 - 175)
    np.testing.assert_allclose(hem, -.04 + .02 * np.cos(centre), atol=.008)


def test_same_coloured_garments_are_left_alone():
    rel, _ = _waist(lambda a: np.full_like(a, -.04))
    assert np.isnan(_hem_height(rel, np.full((len(rel), 3), .4))).all()


# MHR skin indices: pelvis, both hips (the roots of the leg chains).
PELVIS, HIPS = 1, (2, 18)


def _write_torso(path, colours=([90, 95, 100], [215, 195, 160])):
    """A shirt over trousers around hips at y=1, where leg weight fades out 20 cm above the hips, as MHR's does."""
    writer, around = _Writer(), 72
    heights = np.arange(.80, 1.36, .004)
    angle = 2 * np.pi * np.arange(around) / around
    vertices = np.array([[.15 * np.sin(a), y, .15 * np.cos(a)] for y in heights for a in angle], "<f4")
    ring = np.arange(around)
    rows = [np.stack([i * around + ring, i * around + (ring + 1) % around, (i + 1) * around + ring], 1) for i in range(len(heights) - 1)]
    normals = np.stack([vertices[:, 0], np.zeros(len(vertices)), vertices[:, 2]], 1) / .15
    leg = np.clip((1.20 - vertices[:, 1]) / .40, 0, 1)
    joints = np.zeros((len(vertices), 4), "u1"); joints[:, 0] = PELVIS; joints[:, 1] = np.where(vertices[:, 0] < 0, *HIPS)
    weights = np.zeros((len(vertices), 4), "<f4"); weights[:, 0], weights[:, 1] = 1 - leg, leg
    uv = np.stack([np.full(len(vertices), .5), np.where(vertices[:, 1] > .99, .25, .75)], 1).astype("<f4")
    png = io.BytesIO(); Image.fromarray(np.array([[colours[0]], [colours[1]]], np.uint8)).save(png, "PNG")
    attributes = {"POSITION": writer.add(vertices, 5126, "VEC3", 34962), "NORMAL": writer.add(normals.astype("<f4"), 5126, "VEC3", 34962),
                  "TEXCOORD_0": writer.add(uv, 5126, "VEC2", 34962), "JOINTS_0": writer.add(joints, 5121, "VEC4", 34962),
                  "WEIGHTS_0": writer.add(weights, 5126, "VEC4", 34962)}
    indices = writer.add(np.concatenate(rows).astype("<u4").reshape(-1), 5125, "SCALAR", 34963)
    image = writer.add(np.frombuffer(png.getvalue(), np.uint8), 5121, "SCALAR")
    nodes = [{"name": f"bone_{joint:03d}"} for joint in range(127)]
    ibm = np.tile(np.eye(4), (127, 1, 1))
    for joint, x in ((PELVIS, 0.), (HIPS[0], -.1), (HIPS[1], .1)):
        nodes[joint]["translation"] = [x, 1. if joint == PELVIS else 0., 0.]
        ibm[joint, :3, 3] = [-x, -1., 0.]
    nodes[PELVIS]["children"] = list(HIPS)
    nodes.append({"name": "mesh", "mesh": 0, "skin": 0})
    times = writer.add(np.array([0., 1.], "<f4"), 5126, "SCALAR")
    bend = writer.add(np.array([[0, 0, 0, 1], [-np.sin(.7), 0, 0, np.cos(.7)]], "<f4"), 5126, "VEC4")
    document = {"asset": {"version": "2.0"}, "scene": 0, "nodes": nodes, "scenes": [{"nodes": [j for j in range(128) if j not in HIPS]}],
                "images": [{"bufferView": writer.accessors[image]["bufferView"], "mimeType": "image/png"}],
                "textures": [{"source": 0, "sampler": 0}], "samplers": [{"magFilter": 9728, "minFilter": 9728}],
                "materials": [{"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}],
                "meshes": [{"primitives": [{"attributes": attributes, "indices": indices, "material": 0}]}],
                "skins": [{"joints": list(range(127)), "inverseBindMatrices": writer.add(ibm.transpose(0, 2, 1).reshape(-1, 16).astype("<f4"), 5126, "MAT4")}],
                "animations": [{"samplers": [{"input": times, "output": bend}],
                                "channels": [{"sampler": 0, "target": {"node": hip, "path": "rotation"}} for hip in HIPS]}]}
    document.update(buffers=[{"byteLength": len(writer.binary)}], bufferViews=writer.views, accessors=writer.accessors)
    _write_glb(path, document, bytes(writer.binary))


def test_the_shirt_does_not_tear_at_the_waist_in_a_squat(tmp_path):
    _write_torso(tmp_path / "bound.glb")

    report = fix_hem_weights(tmp_path / "bound.glb", tmp_path / "hem.glb")

    assert report["changed_rows"] > 0
    hold, squat = (evaluate_glb_scene(tmp_path / "hem.glb", animation_index=0, time=time, compute_normals=False)[0].vertices.reshape(-1, 72, 3)
                   for time in (0., 1.))
    shirt = hold[:-1, 0, 1] > 1.01
    step = np.linalg.norm(np.diff(squat, axis=0), axis=2)[shirt]
    np.testing.assert_allclose(step, .004, atol=.0005)  # every shirt row keeps its 4 mm distance to the next one


def test_a_gap_in_the_hem_is_bridged_from_both_sides():
    """a bag or a coat tail can hide the hem over a wide sector"""
    hem = np.full(36, -0.04)
    hem[10:17] = np.nan
    hem[17:] = -0.06
    whole = around(hem)
    assert np.isfinite(whole).all() and np.all(np.diff(whole[9:18]) <= 1e-9) and abs(whole[13] + 0.05) < 0.006


def test_two_nearly_equal_colours_of_a_texture_are_no_hem(tmp_path):
    _write_torso(tmp_path / "bound.glb", ([90, 95, 100], [95, 99, 104]))
    assert fix_hem_weights(tmp_path / "bound.glb", tmp_path / "hem.glb")["changed_rows"] == 0
