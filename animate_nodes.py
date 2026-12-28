"""Nodes of the Animate stage: saved character + motion video -> rigged, animated GLB."""
from io import BytesIO
import json
import logging
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import comfy.model_management
from comfy_api.latest import Types, io
from comfy_extras.sam3d_body.export.glb_shared import Rig
from comfy_extras.sam3d_body.export.glb_skeletal import build_glb_skeletal
import folder_paths
import torch

from .character_folder import MANIFEST, read_character
from .mhr_binding.adapters import load_pixal3d_mesh
from .mhr_binding.arm_clearance import apply_arm_clearance
from .mhr_binding.arm_weight_blend import blend_arm_weights
from .mhr_binding.bridge import bridge_t_pose_to_motion
from .mhr_binding.conform import conform_glb
from .mhr_binding.contact_ik import apply_contact_ik
from .mhr_binding.correspondence import align_generated_mesh_to_mhr
from .mhr_binding.crotch_weight_fix import fix_crotch_weights
from .mhr_binding.export import _write_glb, build_animated_glb
from .mhr_binding.floor import stand_on_floor
from .mhr_binding.hand_touch import TOUCH_KEY, hand_touch
from .mhr_binding.eyelid_rims import relax_eyelids
from .mhr_binding.glb import read_glb
from .mhr_binding.grounding import BRIDGE_METADATA_KEY, GROUNDING_METADATA_KEY, prepare_pose_data_for_root_export, solve_ground_motion
from .mhr_binding.hand_stabilization import stabilize_hand_motion
from .mhr_binding.hem_weight_fix import fix_hem_weights
from .mhr_binding.level_pose import LEVEL_KEY, level_pose_to_gravity, use_rest_proportions
from .mhr_binding.neck_weight_blend import blend_neck_weights
from .mhr_binding.picture_placement import place_character
from .mhr_binding.pipeline import bind_generated_mesh
from .mhr_binding.reconstructed_hand_rig import apply_reconstructed_hand_rig, compute_reconstructed_hand_rig
from .mhr_binding.rest_arm_fit import fit_rest_arms
from .mhr_binding.skinning import load_skinned_mesh_frame
from .mhr_binding.unseen_legs import stand_on_unseen_legs
from .mhr_binding.validation import validate_bound_glb, validate_texture_preservation

CATEGORY = "MeRiTA/Animate"
CHARACTER_FOLDER = "merita"  # searched under ComfyUI input and output
FACE_LANDMARKER = os.path.join(folder_paths.models_dir, "mediapipe", "face_landmarker.task")
MHRPoseData = io.Custom("MHR_POSE_DATA")
SAM3DBodyModel = io.Custom("SAM3D_BODY_MODEL")
CHARACTER_TRANSFORM = "merita_character_transform"  # in the fitted rest pose: 4x4 matrix from the character's GLB to the MHR frame


def _saved_characters():
    found = []
    for base, label in ((folder_paths.get_input_directory(), "input"), (folder_paths.get_output_directory(), "output")):
        found += sorted(f"{path.relative_to(base).as_posix()} [{label}]" for path in Path(base, CHARACTER_FOLDER).rglob(MANIFEST))
    return found


def _manifest_path(character):
    """Manifest inside ComfyUI input or output, with no link below that directory."""
    if character.endswith(" [output]"):
        base, name = folder_paths.get_output_directory(), character[:-9]
    else:
        base, name = folder_paths.get_input_directory(), character.removesuffix(" [input]")
    path = Path(base, name)
    if path.name != MANIFEST or not folder_paths.is_within_directory(base, str(path)):
        raise ValueError("Pick a character.json inside the ComfyUI input or output folder.")
    inside = path.relative_to(base)
    if ".." in inside.parts or any(Path(base, *inside.parts[:i + 1]).is_symlink() for i in range(len(inside.parts))):
        raise ValueError("The character folder must not contain links or '..'.")
    if not path.is_file():
        raise ValueError(f"Character not found: {character}")
    return path


class MeRiTA_LoadCharacter(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MeRiTA_LoadCharacter", display_name="Load Character",
            description="Load a character saved by Save Character. Copy its whole folder to input/merita to use it in another ComfyUI.",
            category=CATEGORY,
            inputs=[io.Combo.Input("character", options=_saved_characters(), tooltip="character.json files under input/merita and output/merita.")],
            outputs=[io.File3DGLB.Output("character_glb"), io.Image.Output("front")],
        )

    @classmethod
    def validate_inputs(cls, character):
        try:
            _manifest_path(character)
        except ValueError as error:
            return str(error)
        return True

    @classmethod
    def fingerprint_inputs(cls, character):
        folder = _manifest_path(character).parent
        return [(p.name, p.stat().st_size, p.stat().st_mtime_ns, p.stat().st_ctime_ns) for p in sorted(folder.iterdir())]

    @classmethod
    def execute(cls, character):
        _, glb, front = read_character(_manifest_path(character))
        return io.NodeOutput(Types.File3D(BytesIO(glb), file_format="glb"), torch.from_numpy(front)[None])


class MeRiTA_LevelPoseToGravity(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MeRiTA_LevelPoseToGravity", display_name="Level Motion to Gravity",
            description="Remove the lean SAM 3D Body infers from the camera with one rotation for the whole clip, so real bends keep their lean.",
            category=CATEGORY,
            inputs=[SAM3DBodyModel.Input("sam3d_body_model"), MHRPoseData.Input("pose_data"),
                    io.Combo.Input("reference", options=["clip_median", "first_frame"], default="clip_median",
                                   tooltip="clip_median: the person is upright most of the clip. first_frame: the clip starts upright.")],
            outputs=[MHRPoseData.Output("leveled_pose_data"), io.String.Output("report")],
        )

    @classmethod
    def execute(cls, sam3d_body_model, pose_data, reference):
        comfy.model_management.load_model_gpu(sam3d_body_model)
        leveled, report = level_pose_to_gravity(sam3d_body_model.model, pose_data, 0, reference)
        return io.NodeOutput(leveled, json.dumps(report))


def _place_character(mesh, sam3d_body_model, rest_pose_data, picture):
    """(MHR rest surface, 4x4 character-to-MHR matrix, report): lean and depth from the surfaces, size and position from the picture."""
    with TemporaryDirectory(prefix="merita_", dir=folder_paths.get_temp_directory()) as directory:
        source_path = Path(directory, "mhr_rest.glb")
        source_path.write_bytes(build_glb_skeletal(rest_pose_data, sam3d_body_model, camera_translation="off"))
        source = load_skinned_mesh_frame(source_path, animation_index=0, time=0.0)
    aligned = align_generated_mesh_to_mhr(mesh, source, orientation_policy="front_positive_z", metrics_sample_count=5000)
    placement, report = place_character(aligned.vertices, source, rest_pose_data["frames"][0][0], picture)
    return source, placement @ aligned.transform.matrix, report


class MeRiTA_FitRestArms(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MeRiTA_FitRestArms", display_name="Fit Character to Rest Pose",
            description="Size and place the character over its skeleton by its front view, then lay the arms of the rest pose along the character's own arms.",
            category=CATEGORY,
            inputs=[io.File3DGLB.Input("character_glb"), SAM3DBodyModel.Input("sam3d_body_model"),
                    MHRPoseData.Input("rest_pose_data", tooltip="Pose fitted to the character's front view."),
                    io.Image.Input("front", tooltip="The front view the rest pose was fitted to.")],
            outputs=[MHRPoseData.Output("rest_pose_data"), io.String.Output("report")],
        )

    @classmethod
    def execute(cls, character_glb, sam3d_body_model, rest_pose_data, front):
        with TemporaryDirectory(prefix="merita_", dir=folder_paths.get_temp_directory()) as directory:
            character_path = Path(directory, "character.glb")
            character_glb.save_to(str(character_path))
            mesh = load_pixal3d_mesh(character_path)
        picture = front[0, ..., :3].cpu().numpy()
        source, transform, _ = _place_character(mesh, sam3d_body_model, rest_pose_data, picture)
        vertices = mesh.vertices @ transform[:3, :3].T + transform[:3, 3]
        parents = Rig.from_pose_data(rest_pose_data, sam3d_body_model).parents
        fitted, report = fit_rest_arms(rest_pose_data, vertices, mesh.faces, source.posed_vertices, source.joint_indices, source.weights, parents)
        # arms that pointed elsewhere also pulled the surface fit, so the final placement is measured with the fitted arms
        _, transform, placement = _place_character(mesh, sam3d_body_model, fitted, picture)
        if placement["status"] != "placed":
            logging.warning("MeRiTA: character size not taken from the front view: %s", placement["reason"])
        return io.NodeOutput({**fitted, CHARACTER_TRANSFORM: transform}, json.dumps({"placement": placement, **report}))


def bridge_length(hold, bridge, fps):
    """both counts are frames of a 24 fps video"""
    return tuple(max(1, round(n * (fps or 24.0) / 24.0)) for n in (hold, bridge))


def mark_motion_start(path, frame, touch=None, level=None):
    """The animation tells its later steps at which of its frames the motion video begins, what the hands lay on (hand_touch), and how the motion was levelled"""
    notes = {"merita_first_motion_frame": None if frame is None else int(frame), TOUCH_KEY: touch, LEVEL_KEY: level}
    notes = {key: value for key, value in notes.items() if value is not None}
    if not notes:
        return
    document, binary = read_glb(path)
    document["animations"][0].setdefault("extras", {}).update(notes)
    _write_glb(Path(path), document, bytes(binary))


class MeRiTA_TPoseBridge(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MeRiTA_TPoseBridge", display_name="Bridge Rest Pose to Motion",
            description="Give the motion the character's own bone lengths, start the clip from its own pose and move smoothly into the first video frame. "
                        "Legs the video does not show stand as in the rest pose.",
            category=CATEGORY,
            inputs=[SAM3DBodyModel.Input("sam3d_body_model"), MHRPoseData.Input("rest_pose_data"), MHRPoseData.Input("motion_pose_data"),
                    io.Int.Input("hold_frames", default=12, min=1, max=240, tooltip="How long the rest pose is held, in frames of a 24 fps video."),
                    io.Int.Input("bridge_frames", default=24, min=1, max=240, tooltip="How long it takes from the rest pose to the first motion frame, in frames of a 24 fps video."),
                    io.Float.Input("fps", optional=True, force_input=True, tooltip="Frame rate of the motion video. Without it 24.")],
            outputs=[MHRPoseData.Output("bridged_pose_data")],
        )

    @classmethod
    def execute(cls, sam3d_body_model, rest_pose_data, motion_pose_data, hold_frames, bridge_frames, fps=None):
        hold_frames, bridge_frames = bridge_length(hold_frames, bridge_frames, fps)
        comfy.model_management.load_model_gpu(sam3d_body_model)
        motion_pose_data = use_rest_proportions(sam3d_body_model.model, motion_pose_data, rest_pose_data, 0)
        rig = Rig.from_pose_data(rest_pose_data, sam3d_body_model)
        motion_pose_data, unseen = stand_on_unseen_legs(motion_pose_data, rest_pose_data, rig, 0, fps or 24.0)
        if any(unseen["frames"].values()):
            logging.info("MeRiTA: legs outside the picture stand as in the rest pose: %s of %d frames", unseen["frames"], unseen["of"])
        bridged, _ = bridge_t_pose_to_motion(rest_pose_data, motion_pose_data, rig.parents, hold_frames=hold_frames,
                                             bridge_frames=bridge_frames, easing="smootherstep", person_index=0)
        return io.NodeOutput(bridged)


class MeRiTA_GroundMotion(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MeRiTA_GroundMotion", display_name="Solve Ground Motion",
            description="Recover root travel from foot contacts.",
            category=CATEGORY,
            inputs=[MHRPoseData.Input("pose_data"), io.Float.Input("fps", force_input=True, tooltip="Frame rate of the motion video."),
                    io.Combo.Input("strength", options=["off", "safe_auto", "strong"], default="safe_auto")],
            outputs=[MHRPoseData.Output("grounded_pose_data"), io.String.Output("report")],
        )

    @classmethod
    def execute(cls, pose_data, fps, strength):
        grounded, metrics = solve_ground_motion(pose_data, fps=fps, person_index=0, ground_motion_preset=strength,
                                                camera_translation_cue="preset", contact_lock="preset")
        return io.NodeOutput(grounded, json.dumps(metrics, sort_keys=True))


class MeRiTA_BindCharacter(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MeRiTA_BindCharacter", display_name="Bind Character to Rig",
            description="Bind the static character to the MHR skeleton, fit finger joints into its own hands and add the motion.",
            category=CATEGORY,
            inputs=[io.File3DGLB.Input("character_glb"), SAM3DBodyModel.Input("sam3d_body_model"),
                    MHRPoseData.Input("rest_pose_data", tooltip="Rest pose from Fit Character to Rest Pose."),
                    MHRPoseData.Input("motion_pose_data"),
                    io.Float.Input("fps", force_input=True, tooltip="Frame rate of the motion video.")],
            outputs=[io.File3DGLB.Output("animated_glb"), io.File3DGLB.Output("rigged_rest_glb"), io.String.Output("report")],
        )

    @classmethod
    def execute(cls, character_glb, sam3d_body_model, rest_pose_data, motion_pose_data, fps):
        if CHARACTER_TRANSFORM not in rest_pose_data:
            raise ValueError("Connect the rest pose from Fit Character to Rest Pose.")
        with TemporaryDirectory(prefix="merita_", dir=folder_paths.get_temp_directory()) as directory:
            directory = Path(directory)
            character_path, source_path, motion_path, animated_path, rest_path = (
                directory / f"{name}.glb" for name in ("character", "mhr_rest", "mhr_motion", "animated", "rest"))
            character_glb.save_to(str(character_path))
            mesh = load_pixal3d_mesh(character_path)
            mesh.metadata["model_transform"] = rest_pose_data[CHARACTER_TRANSFORM]
            source_path.write_bytes(build_glb_skeletal(rest_pose_data, sam3d_body_model, fps=fps, camera_translation="off"))
            parents = sam3d_body_model.model.head_pose.mhr.skel_joint_parents.detach().cpu().numpy()
            motion, hand_metrics = stabilize_hand_motion(motion_pose_data, parents, person_index=0, preset="safe_auto")
            motion, root_motion = prepare_pose_data_for_root_export(motion)
            motion_path.write_bytes(build_glb_skeletal(motion, sam3d_body_model, fps=fps, camera_translation="absolute" if root_motion else "off"))
            source_frame = load_skinned_mesh_frame(source_path, animation_index=0, time=0.0)
            result = bind_generated_mesh(
                mesh, source_frame, motion_path, output_path=animated_path, refine_icp=False, keep_mhr_debug=False,
                double_sided_materials=False, refinement_preset="safe_auto", uv_gutter="off", hand_constraints="preset",
                weight_refinement="preset", hand_vertex_mask=rest_pose_data.get("hand_vert_mask"),
                cancel_check=comfy.model_management.throw_exception_if_processing_interrupted,
            )
            best = result.method_results[result.best_method]
            build_animated_glb(rest_path, mesh, best.rest_vertices, best.correspondence.joint_indices, best.correspondence.weights,
                               source_frame, keep_mhr_debug=False, double_sided_materials=False)
            texture = validate_texture_preservation(mesh, rest_path)
            if not all(texture[key] for key in ("uv_count_unchanged", "texture_images_preserved", "material_count_preserved")):
                raise ValueError(f"Binding changed the character's textures: {texture}")
            hand_rig = compute_reconstructed_hand_rig(rest_path, source_path)
            metrics = {**result.metrics, "fps": fps, "ground_motion": motion_pose_data.get(GROUNDING_METADATA_KEY), "hand_motion_cleanup": hand_metrics,
                       "root_motion_exported": root_motion, "rest_texture": texture,
                       "reconstructed_hand_rig": apply_reconstructed_hand_rig(rest_path, hand_rig, rest_path)}
            apply_reconstructed_hand_rig(animated_path, hand_rig, animated_path)
            metrics["arm_weight_blend"] = blend_arm_weights(rest_path, rest_path)
            blend_arm_weights(animated_path, animated_path)
            first_frame = motion_pose_data.get(BRIDGE_METADATA_KEY, {}).get("first_motion_frame")
            touch = hand_touch(motion, source_frame.faces, source_frame.joint_indices, source_frame.weights, parents, first_frame)
            if touch is None:
                logging.warning("MeRiTA: what the hands touched is not noted: the motion does not hold the surface the character was bound with")
            mark_motion_start(animated_path, first_frame, touch, motion_pose_data.get(LEVEL_KEY))
            for name, path in (("rest_validation", rest_path), ("animated_validation", animated_path)):
                metrics[name] = validate_bound_glb(path)
                if not metrics[name]["valid"]:
                    raise ValueError(f"The bound character is not a valid GLB: {metrics[name]['errors']}")
            animated, rest = (Types.File3D(BytesIO(path.read_bytes()), file_format="glb") for path in (animated_path, rest_path))
        return io.NodeOutput(animated, rest, json.dumps(metrics, sort_keys=True))


class MeRiTA_FinishCharacter(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MeRiTA_FinishCharacter", display_name="Finish and Save Animation",
            description="Plant the feet, smooth the neck and shirt hem weights, keep the arms out of the body, relax eyelid rims, then save the animated GLB and a report.",
            category=CATEGORY,
            inputs=[io.File3DGLB.Input("animated_glb"),
                    io.Boolean.Input("contact_ik", default=True, tooltip="Plant the feet, and stand the character on y = 0."),
                    io.Boolean.Input("neck_blend", default=True, tooltip="Smooth the weight seam between spine and head."),
                    io.Boolean.Input("hem_fix", default=True, tooltip="Keep an untucked shirt hem and the crotch of the trousers from following a raised thigh."),
                    io.Boolean.Input("arm_clearance", default=True, tooltip="Turn the arms out where they would sink into the character's body."),
                    io.Boolean.Input("eyelid_relax", default=True,
                                     tooltip="Needs the mediapipe package and models/mediapipe/face_landmarker.task; skipped with a warning without them."),
                    io.String.Input("filename_prefix", default="merita/animated")],
            outputs=[io.File3DGLB.Output("animated_glb"), io.String.Output("report")],
            is_output_node=True,
        )

    @classmethod
    def execute(cls, animated_glb, contact_ik, neck_blend, hem_fix, arm_clearance, eyelid_relax, filename_prefix):
        data, metrics = animated_glb.get_bytes(), {}
        if contact_ik:
            data, metrics["contact_ik"] = apply_contact_ik(data)
        with TemporaryDirectory(prefix="merita_", dir=folder_paths.get_temp_directory()) as directory:
            current = Path(directory, "bound.glb")
            current.write_bytes(data)
            if neck_blend:
                metrics["neck_blend"] = blend_neck_weights(current, Path(directory, "neck.glb"))
                current = Path(directory, "neck.glb")
            if hem_fix:
                metrics["hem_fix"] = fix_hem_weights(current, Path(directory, "hem.glb"))
                metrics["crotch_fix"] = fix_crotch_weights(Path(directory, "hem.glb"), Path(directory, "crotch.glb"))
                current = Path(directory, "crotch.glb")
            if arm_clearance:
                data, metrics["arm_clearance"] = apply_arm_clearance(current.read_bytes(), comfy.model_management.throw_exception_if_processing_interrupted)
                current = Path(directory, "arms.glb")
                current.write_bytes(data)
            if eyelid_relax:
                if not os.path.isfile(FACE_LANDMARKER):
                    metrics["eyelid_relax"] = {"status": "skipped", "reason": "models/mediapipe/face_landmarker.task is missing"}
                else:
                    try:
                        metrics["eyelid_relax"], _ = relax_eyelids(current, Path(directory, "eyelid.glb"), FACE_LANDMARKER)
                        current = Path(directory, "eyelid.glb")
                    except (ImportError, OSError) as error:  # OSError: its C library needs libGLESv2 and libEGL
                        metrics["eyelid_relax"] = {"status": "skipped", "reason": f"mediapipe is not usable: {error}"}
                    except ValueError as error:  # eyes under a cap, or a face it does not find
                        metrics["eyelid_relax"] = {"status": "skipped", "reason": f"the eyes were not found: {error}"}
                if metrics["eyelid_relax"]["status"] != "accepted":
                    logging.warning("MeRiTA: eyelid relaxation not applied: %s", metrics["eyelid_relax"]["reason"])
            if contact_ik:
                metrics["floor"] = stand_on_floor(current, Path(directory, "floor.glb"))
                current = Path(directory, "floor.glb")
            data, metrics["glb_repairs"] = conform_glb(current.read_bytes())
        folder, name, counter, _, _ = folder_paths.get_save_image_path(filename_prefix, folder_paths.get_output_directory())
        path = Path(folder, f"{name}_{counter:05}_.glb")
        path.write_bytes(data)
        report = json.dumps(metrics, indent=1)
        path.with_suffix(".json").write_text(report)
        return io.NodeOutput(Types.File3D(BytesIO(data), file_format="glb"), report)


ANIMATE_NODES = [MeRiTA_LoadCharacter, MeRiTA_LevelPoseToGravity, MeRiTA_FitRestArms, MeRiTA_TPoseBridge, MeRiTA_GroundMotion,
                 MeRiTA_BindCharacter, MeRiTA_FinishCharacter]
