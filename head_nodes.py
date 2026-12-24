"""Nodes of the optional Head stage: portraits of the character + a face video -> moving face and photographed hair."""
from io import BytesIO
from importlib.util import find_spec
import json
import logging
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp

import comfy.model_management
import comfy.utils
from comfy_api.latest import Types, io
import folder_paths
import numpy as np
import torch

from .mhr_binding.conform import conform_glb

CATEGORY = "MeRiTA/Head"
MODELS = Path(folder_paths.models_dir, "gnm")
Crops = io.Custom("MERITA_HEAD_CROPS")
Head = io.Custom("MERITA_HEAD")
FaceMotion = io.Custom("MERITA_FACE_MOTION")
FACE_VIEWS = ("front", "right", "left")
VIEWS = (*FACE_VIEWS, "back")


def _problem():
    """what is missing for the moving head, as a sentence, or None"""
    packages = [name for module, name in (("cv2", "opencv-python-headless"), ("ai_edge_litert", "ai-edge-litert")) if find_spec(module) is None]
    if packages:
        return f"The moving head needs the Python package {' and '.join(packages)}. The README tells how to install it."
    from .moving_head.gnm import missing_files
    missing = missing_files(MODELS)
    if missing:
        return f"The head model is not complete. Missing in {MODELS}: {', '.join(missing)}. The README tells where to get the files."


def _models():
    problem = _problem()
    if problem:
        raise FileNotFoundError(problem)
    return MODELS


def _picture(image):
    return (image[0, ..., :3].cpu().numpy() * 255).round().clip(0, 255).astype(np.uint8)


def _portraits(images, names):
    if len(images) != len(names):
        raise ValueError(f"Expected {len(names)} portraits in the order {', '.join(names)}, got {len(images)}.")
    pictures = {name: _picture(image) for name, image in zip(names, images)}
    for name, picture in pictures.items():
        if picture.shape[:2] != (1024, 1024):
            raise ValueError(f"The {name} portrait must be 1024 x 1024 pixels, not {picture.shape[1]} x {picture.shape[0]}.")
    return pictures


def _masks(masks, names):
    if len(masks) != len(names):
        raise ValueError(f"Expected {len(names)} masks in the order {', '.join(names)}, got {len(masks)}.")
    masks = {name: mask.reshape(-1, *mask.shape[-2:]).amax(0).cpu().numpy() > 0.5 for name, mask in zip(names, masks)}
    if any(mask.shape != (1024, 1024) for mask in masks.values()):
        raise ValueError("The masks must be 1024 x 1024 pixels like the portraits.")
    return masks


def _temp():
    folder = Path(folder_paths.get_temp_directory())
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def _detector(device):
    from .moving_head.gnm import FaceDetector
    if device == "gpu":
        comfy.model_management.free_memory(4 * 1024**3, comfy.model_management.get_torch_device())
        try:
            return FaceDetector(_models(), "gpu")
        except Exception as error:  # no usable Vulkan driver: the package raises its own error types
            if isinstance(error, (FileNotFoundError, ImportError)) or "ai-edge-litert" in str(error):
                raise
            logging.warning("MeRiTA: the face detector does not run on the GPU (%s); using the CPU, about 2 seconds per frame.", error)
    return FaceDetector(_models(), "cpu")


DEVICE = io.Combo.Input("device", options=["gpu", "cpu"], default="gpu", tooltip="Where the face detector runs. gpu needs a Vulkan driver; without one the node uses the CPU.")


class MeRiTA_HeadCrops(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MeRiTA_HeadCrops", display_name="Crop Heads",
            description="Cut the head out of the four views of the character sheet, as 1024 x 1024 pictures.",
            category=CATEGORY,
            inputs=[io.Image.Input("front", tooltip="The front view from Split Character Sheet, or a larger picture of the same standing figure on a plain background. Best is the picture that the sheet and the motion video were made from: the face then keeps its proportions."),
                    *[io.Image.Input(view) for view in ("right", "back", "left")]],
            outputs=[io.Image.Output("face_views", is_output_list=True, tooltip="Front, right and left. Every node after this runs once for each."),
                     io.Image.Output("back_view"), Crops.Output("head_crops")],
        )

    @classmethod
    def execute(cls, front, right, back, left):
        from .moving_head.pipeline import head_crop
        found = {name: head_crop(_picture(image)) for name, image in {"front": front, "right": right, "left": left, "back": back}.items()}
        images = {name: torch.from_numpy(picture.astype(np.float32) / 255)[None] for name, (picture, _) in found.items()}
        return io.NodeOutput([images[name] for name in FACE_VIEWS], images["back"], {name: crop for name, (_, crop) in found.items()})


class MeRiTA_FitHead(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MeRiTA_FitHead", display_name="Fit Face to Character",
            description="Fit the GNM head model to the animated character and its portraits, and give the head the face shape of the portraits.",
            category=CATEGORY, is_input_list=True,
            inputs=[io.File3DGLB.Input("animated_glb"), io.Image.Input("portraits", tooltip="Front, right and left portrait, 1024 x 1024, lips closed."), DEVICE],
            outputs=[Head.Output("head"), io.String.Output("report")],
        )

    @classmethod
    def validate_inputs(cls, device):
        return _problem() or True  # said before the run starts, not after the animation is made

    @classmethod
    def execute(cls, animated_glb, portraits, device):
        from .moving_head.pipeline import fit_head
        models, portraits = _models(), _portraits(portraits, FACE_VIEWS)
        folder = Path(mkdtemp(prefix="merita_head_", dir=_temp()))  # kept: the cached head refers to it. ComfyUI empties temp when it starts
        (folder / "animated.glb").write_bytes(animated_glb[0].get_bytes())
        report = fit_head(folder / "animated.glb", folder, portraits, _detector(device[0]), models)
        return io.NodeOutput({"folder": str(folder), "portraits": portraits}, json.dumps(report, indent=1, default=float))


class MeRiTA_FollowFace(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MeRiTA_FollowFace", display_name="Follow Face in Video",
            description="Expression and gaze of every video frame. Use the motion video itself, or a close-up that starts at the same moment.",
            category=CATEGORY,
            inputs=[Head.Input("head"), io.Image.Input("frames", tooltip="One face in every frame, resting in the first five frames unless there is a rest picture."), DEVICE,
                    io.Image.Input("rest", optional=True, tooltip="The same person with a calm face and a closed mouth, for a video that does not start at rest: a frame from elsewhere in the video, or a photo."),
                    io.Float.Input("fps", optional=True, force_input=True, tooltip="Frame rate of this video. Connect it, so that a close-up with another frame rate than the motion video stays in time.")],
            outputs=[FaceMotion.Output("face_motion"), io.String.Output("report")],
        )

    @classmethod
    def execute(cls, head, frames, device, rest=None, fps=None):
        from .moving_head.pipeline import follow_face
        bar = comfy.utils.ProgressBar(len(frames))

        def progress(done, total):
            comfy.model_management.throw_exception_if_processing_interrupted()
            bar.update_absolute(done, total)

        pictures = [(frame[..., :3].cpu().numpy() * 255).round().clip(0, 255).astype(np.uint8) for frame in frames]
        motion, report = follow_face(pictures, head["folder"], _detector(device), _models(), progress, None if rest is None else _picture(rest), fps)
        return io.NodeOutput(motion, json.dumps(report, indent=1))


class MeRiTA_BuildFace(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MeRiTA_BuildFace", display_name="Build Moving Face",
            description="Replace the face of the animated character with one that has a mouth, teeth, tongue, eyes and lids, and let it follow the face motion.",
            category=CATEGORY, is_input_list=True,
            inputs=[Head.Input("head"), FaceMotion.Input("face_motion"),
                    io.Image.Input("tied_portraits", tooltip="The same three portraits with the hair tied back: front, right, left.")],
            outputs=[io.File3DGLB.Output("animated_glb"), io.String.Output("report")],
        )

    @classmethod
    def execute(cls, head, face_motion, tied_portraits):
        from .moving_head.pipeline import make_face
        head, tied = head[0], _portraits(tied_portraits, FACE_VIEWS)
        with TemporaryDirectory(prefix="merita_face_", dir=_temp()) as folder:
            out = Path(folder, "face.glb")
            report = make_face(head["folder"], folder, face_motion[0], head["portraits"], tied, _models(), out,
                               comfy.model_management.throw_exception_if_processing_interrupted)
            data, report["glb_repairs"] = conform_glb(out.read_bytes())
        return io.NodeOutput(Types.File3D(BytesIO(data), file_format="glb"), json.dumps(report, indent=1, default=float))


class MeRiTA_PhotoHair(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MeRiTA_PhotoHair", display_name="Photo Hair",
            description="Replace the lumpy generated hair with a smooth body that carries the hair of the portraits, with fine strands on top.",
            category=CATEGORY, is_input_list=True,
            inputs=[io.File3DGLB.Input("animated_glb", tooltip="From Build Moving Face."), Head.Input("head"), Crops.Input("head_crops"), io.Image.Input("back_portrait"),
                    io.Mask.Input("hair_masks", tooltip="Hair in the front, right and left portrait."), io.Mask.Input("ear_masks", tooltip="Ears in the front, right and left portrait."),
                    io.Mask.Input("back_hair_mask"), io.Mask.Input("back_ear_mask")],
            outputs=[io.File3DGLB.Output("animated_glb"), io.String.Output("report")],
        )

    @classmethod
    def execute(cls, animated_glb, head, head_crops, back_portrait, hair_masks, ear_masks, back_hair_mask, back_ear_mask):
        from .moving_head.pipeline import make_hair
        head = head[0]
        portraits = {**head["portraits"], **_portraits(back_portrait, ("back",))}
        hair, ears = _masks([*hair_masks, *back_hair_mask], VIEWS), _masks([*ear_masks, *back_ear_mask], VIEWS)
        with TemporaryDirectory(prefix="merita_hair_", dir=_temp()) as folder:
            face, out = Path(folder, "face.glb"), Path(folder, "hair.glb")
            face.write_bytes(animated_glb[0].get_bytes())
            report = make_hair(face, head["folder"], portraits, head_crops[0], hair, ears, _models(), out)
            data, report["glb_repairs"] = conform_glb(out.read_bytes())
        return io.NodeOutput(Types.File3D(BytesIO(data), file_format="glb"), json.dumps(report, indent=1, default=float))


HEAD_NODES = [MeRiTA_HeadCrops, MeRiTA_FitHead, MeRiTA_FollowFace, MeRiTA_BuildFace, MeRiTA_PhotoHair]
