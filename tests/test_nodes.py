from io import BytesIO
import json
from types import SimpleNamespace
import sys

import numpy as np
import pytest
import torch
import trimesh


def as_mesh(shape):
    from comfy_api.latest import Types
    return Types.MESH(vertices=torch.from_numpy(np.array(shape.vertices, "f4"))[None], faces=torch.from_numpy(np.array(shape.faces, "i8"))[None])


def test_a_refinement_with_a_hole_is_made_again(merita):
    """The thin wall of the clothes is sometimes torn open, another seed closes it"""
    whole = trimesh.creation.box((0.5, 1.8, 0.3)).subdivide_to_size(0.04)
    centre = whole.triangles_center
    torn = whole.copy()
    torn.update_faces(~((centre[:, 2] < -0.149) & (np.linalg.norm(centre[:, :2] - [0, 0.3], axis=1) < 0.08)))
    tried = []

    class Handle:
        def __init__(self, bad):
            self.bad = bad

        def _load(self, progress, device):
            return None

        def refine(self, image, mesh, resolution, steps, seed):
            tried.append(seed)
            made = (torn if seed in self.bad else whole).copy()
            made.apply_transform(np.diag([0.5, 0.5, 0.5, 1]))  # it comes back in a scale of its own
            return made, {"status": "succeeded"}

    run = lambda bad: merita.generate_nodes.MeRiTA_Hi3DDirectRefine.execute(Handle(bad), torch.ones(1, 4, 4, 3), torch.zeros(1, 4, 4), as_mesh(whole), "1536", 25, 7).result
    refined, report = run([7])
    assert tried == [7, 8] and refined.faces.shape[1] == len(whole.faces)
    assert json.loads(report)["seed"] == 8 and json.loads(report)["holes"][1] == 0 < json.loads(report)["holes"][0]
    tried.clear()
    assert json.loads(run([])[1])["holes"] == [0] and tried == [7]
    tried.clear()
    assert run([7, 8, 9])[0].faces.shape[1] == len(torn.faces) and tried == [7, 8, 9]


def test_hi3d_direct_pass_uses_the_unmodified_handle(merita, monkeypatch):
    calls = {}

    class Pipeline:
        def _adaptive_voxelize(self, mesh, resolution, budget):
            calls["voxelize"] = (resolution, budget)
            return "coords"

        def refine_voxels(self, image, coords, structure, resolution, num_inference_steps, seed):
            calls["refine"] = (image.mode, image.getpixel((0, 0)), coords, structure, resolution, num_inference_steps, seed)
            return SimpleNamespace(mesh=trimesh.creation.box((1, 2, 0.5)))

        def __call__(self, *_, **__):
            raise AssertionError("the 512/1024/1536 ladder must not run")

    class Handle:
        pipeline = Pipeline()

        def _load(self, progress, device):
            return self.pipeline

        def refine(self, image, mesh, resolution, steps, seed):
            pipeline = self._load(None, None)
            pipeline.progress_callback = "seen"
            return pipeline(image, mesh, resolution=resolution, num_inference_steps=steps, seed=seed).mesh, {"status": "succeeded"}

    for name, attributes in {"sparc3d": {}, "sparc3d.pipelines": {}, "sparc3d.sparcubes": {},
                             "sparc3d.pipelines.sparc3d_pipeline": {"OUTPUT_RESOLUTIONS": (512, 1024, 1536), "STRUCTURE_RESOLUTIONS": (64, 128, 192), "PASS_BUDGETS": (1, 2, 3)},
                             "sparc3d.sparcubes.postprocess": {"validate_mesh": lambda mesh: mesh}}.items():
        monkeypatch.setitem(sys.modules, name, SimpleNamespace(**attributes))
    handle = Handle()
    mesh = as_mesh(trimesh.creation.box((1, 2, 0.5)))
    background = torch.ones(1, 4, 4)
    _, report = merita.generate_nodes.MeRiTA_Hi3DDirectRefine.execute(handle, torch.ones(1, 4, 4, 3), background, mesh, "1536", 25, 0).result
    assert calls == {"voxelize": (192, 3), "refine": ("RGBA", (255, 255, 255, 0), "coords", 192, 1536, 25, 0)}
    assert json.loads(report)["passes"] == "direct"
    assert handle.pipeline.progress_callback == "seen" and "_load" not in vars(handle)


@pytest.mark.parametrize("landmarker, broken, reason", [(True, None, "mediapipe is not usable"), (True, OSError("libGLESv2.so.2"), "libGLESv2.so.2"),
                                                        (False, None, "face_landmarker.task is missing")])
def test_missing_eyelid_dependencies_are_reported_as_skipped(merita, folders, monkeypatch, caplog, landmarker, broken, reason):
    from comfy_api.latest import Types
    from rig_fixture import _write
    nodes = merita.animate_nodes
    monkeypatch.setitem(sys.modules, "mediapipe", None)
    if broken:
        def unloadable(*_):
            raise broken
        monkeypatch.setattr(nodes, "relax_eyelids", unloadable)
    monkeypatch.setattr(nodes, "FACE_LANDMARKER", str(folders / "face.task"))
    if landmarker:
        (folders / "face.task").write_bytes(b"")
    _write(folders / "rig.glb", .03, textured=True)
    source = (folders / "rig.glb").read_bytes()
    _, report = nodes.MeRiTA_FinishCharacter.execute(Types.File3D(BytesIO(source), file_format="glb"), False, False, False, False, True, "merita/clip").result
    assert json.loads(report)["eyelid_relax"]["status"] == "skipped" and reason in json.loads(report)["eyelid_relax"]["reason"]
    assert reason in caplog.text
    assert (folders / "output/merita/clip_00001_.glb").read_bytes() == source
    assert json.loads((folders / "output/merita/clip_00001_.json").read_text()) == json.loads(report)


def test_the_bridge_lasts_as_long_at_every_frame_rate(merita):
    bridge_length = merita.animate_nodes.bridge_length
    assert bridge_length(12, 24, None) == bridge_length(12, 24, 24.0) == bridge_length(12, 24, 23.976) == (12, 24)
    assert bridge_length(12, 24, 60.0) == (30, 60) and bridge_length(1, 1, 8.0) == (1, 1)


def test_the_file_tells_where_the_motion_video_begins(merita, tmp_path):
    from importlib import import_module
    from test_arm_clearance import _write
    _write(tmp_path / "a.glb", 45)
    read = import_module(f"{merita.__name__}.mhr_binding.glb").read_glb
    before = read(tmp_path / "a.glb")
    merita.animate_nodes.mark_motion_start(tmp_path / "a.glb", 35)
    after = read(tmp_path / "a.glb")
    assert after[0]["animations"][0]["extras"]["merita_first_motion_frame"] == 35 and bytes(after[1])[: len(before[1])] == bytes(before[1])
    clock = import_module(f"{merita.__name__}.moving_head.pipeline").animation_clock(tmp_path / "a.glb")
    assert clock[2] == 35
    merita.animate_nodes.mark_motion_start(tmp_path / "a.glb", None)


def test_binding_notes_what_the_hands_lay_on(merita, folders, monkeypatch):
    """the finishing step only has the bound file: the surface of the estimator is gone by then"""
    from importlib import import_module
    from types import SimpleNamespace
    from test_arm_clearance import _write
    nodes, seen = merita.animate_nodes, {}
    read = import_module(f"{merita.__name__}.mhr_binding.glb").read_glb
    motion = {"frames": "after the hand cleanup and the root export"}
    note = {"left": {"joints": [42], "mm": [[3]]}}
    head_pose = SimpleNamespace(mhr=SimpleNamespace(skel_joint_parents=SimpleNamespace(detach=lambda: SimpleNamespace(cpu=lambda: SimpleNamespace(numpy=lambda: "parents")))))
    source = SimpleNamespace(faces="faces", joint_indices="joints", weights="weights")

    def bind(*_, output_path, **__):
        _write(output_path, 45)
        method = SimpleNamespace(rest_vertices=None, correspondence=SimpleNamespace(joint_indices=None, weights=None))
        return SimpleNamespace(method_results={"best": method}, best_method="best", metrics={})

    def touch(*args):
        seen["args"] = args
        return note

    for name, fake in {
        "load_pixal3d_mesh": lambda _: SimpleNamespace(metadata={}), "build_glb_skeletal": lambda *_, **__: b"glb",
        "stabilize_hand_motion": lambda *_, **__: ({}, {}), "prepare_pose_data_for_root_export": lambda _: (motion, False),
        "load_skinned_mesh_frame": lambda *_, **__: source, "bind_generated_mesh": bind,
        "build_animated_glb": lambda path, *_, **__: path.write_bytes(b"rest"),
        "validate_texture_preservation": lambda *_: dict.fromkeys(("uv_count_unchanged", "texture_images_preserved", "material_count_preserved"), True),
        "compute_reconstructed_hand_rig": lambda *_: None, "apply_reconstructed_hand_rig": lambda *_: {},
        "blend_arm_weights": lambda *_: {}, "validate_bound_glb": lambda _: {"valid": True}, "hand_touch": touch,
    }.items():
        monkeypatch.setattr(nodes, name, fake)
    pose = {nodes.BRIDGE_METADATA_KEY: {"first_motion_frame": 35}}
    animated = nodes.MeRiTA_BindCharacter.execute(SimpleNamespace(save_to=lambda _: None), SimpleNamespace(model=SimpleNamespace(head_pose=head_pose)),
                                                  {nodes.CHARACTER_TRANSFORM: None}, pose, 24.).result[0]
    assert seen["args"] == (motion, "faces", "joints", "weights", "parents", 35)
    (folders / "out.glb").write_bytes(animated.get_bytes())
    extras = read(folders / "out.glb")[0]["animations"][0]["extras"]
    assert extras == {"merita_first_motion_frame": 35, "merita_hand_touch": note}
