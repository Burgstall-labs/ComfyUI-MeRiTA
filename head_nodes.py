"""Nodes of the optional Head stage: portraits of the character + a face video -> moving face, and hair from the portraits."""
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
Glasses = io.Custom("MERITA_GLASSES")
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


def _face_and_hair(images):
    """Long hair has the three views twice: (the pictures of the head, the larger ones that hold all of the hair or None)"""
    images = list(images)
    n = len(FACE_VIEWS)
    return (images[:n], images[n:]) if len(images) == 2 * n else (images, None)


def _views(images, names):
    if len(images) != len(names):
        raise ValueError(f"Expected {len(names)} portraits in the order {', '.join(names)}, got {len(images)}.")
    return {name: _picture(image) for name, image in zip(names, images)}


def _portraits(images, names):
    pictures = _views(images, names)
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
            outputs=[io.Image.Output("face_views", is_output_list=True, tooltip="Front, right and left, and for long hair the same three once more with all of the hair. Every node after this runs once for each."),
                     io.Image.Output("back_view"), Crops.Output("head_crops")],
        )

    @classmethod
    def execute(cls, front, right, back, left):
        from .moving_head.pipeline import HEAD_TOP, head_crop, long_hair
        views = {name: _picture(image) for name, image in {"front": front, "right": right, "left": left, "back": back}.items()}
        found = {name: head_crop(view) for name, view in views.items()}
        tensor = lambda picture: torch.from_numpy(picture.astype(np.float32) / 255)[None]
        faces, crops = [tensor(found[name][0]) for name in FACE_VIEWS], {name: crop for name, (_, crop) in found.items()}
        length = long_hair(views)
        if length is None:
            crops["figures"] = views  # they show the garment further down than the portraits do
            return io.NodeOutput(faces, tensor(found["back"][0]), crops)
        # long hair gets pictures of its own that hold all of it: the same three views again and a larger one from behind
        found = {name: head_crop(view, (length + 0.02) / (1 - HEAD_TOP)) for name, view in views.items()}
        crops["hair"] = {name: crop for name, (_, crop) in found.items()}
        crops["back"], crops["hair_length"] = crops["hair"]["back"], length
        return io.NodeOutput([*faces, *(tensor(found[name][0]) for name in FACE_VIEWS)], tensor(found["back"][0]), crops)


class MeRiTA_TakeOffGlasses(io.ComfyNode):
    """The second set of pictures is only made for a character with glasses"""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MeRiTA_TakeOffGlasses", display_name="Take Off Glasses",
            description="Take glasses out of the portraits, so that the face does not grow together with them. The hair step puts them back as a stiff part of their own. "
                        "Without glasses the portraits pass unchanged and the pictures without glasses are not made at all.",
            category=CATEGORY, is_input_list=True,
            inputs=[io.Image.Input("portraits", tooltip="Front, right and left portrait, 1024 x 1024. For long hair the three larger ones after them."),
                    io.Mask.Input("glasses_masks", tooltip="Glasses in the same pictures; empty without glasses."),
                    io.Image.Input("bare_portraits", lazy=True, tooltip="The same pictures without glasses, nothing else changed.")],
            outputs=[io.Image.Output("portraits", is_output_list=True), Glasses.Output("glasses")],
        )

    @staticmethod
    def _worn(masks):
        from .moving_head.pipeline import worn
        masks = _face_and_hair(masks)
        found = _masks(masks[0], FACE_VIEWS)
        return (found, masks[1] and _masks(masks[1], FACE_VIEWS)) if worn(found) else None

    @classmethod
    def check_lazy_status(cls, portraits, glasses_masks, bare_portraits=(None,)):
        return ["bare_portraits"] if bare_portraits[0] is None and cls._worn(glasses_masks) else []

    @classmethod
    def execute(cls, portraits, glasses_masks, bare_portraits=(None,)):
        from .moving_head.pipeline import take_off
        found = cls._worn(glasses_masks)
        if not found:
            return io.NodeOutput(portraits, None)
        if bare_portraits[0] is None:
            raise ValueError("The character wears glasses: connect the same portraits without glasses.")
        sets = [take_off(_portraits(p, FACE_VIEWS), _portraits(b, FACE_VIEWS), m) for p, b, m in zip(_face_and_hair(portraits), _face_and_hair(bare_portraits), found) if p]
        clean = [torch.from_numpy(s["clean"][name].astype(np.float32) / 255)[None] for s in sets for name in FACE_VIEWS]
        return io.NodeOutput(clean, sets[0])


class MeRiTA_FitHead(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MeRiTA_FitHead", display_name="Fit Face to Character",
            description="Fit the GNM head model to the animated character and its portraits, and give the head the face shape of the portraits.",
            category=CATEGORY, is_input_list=True,
            inputs=[io.File3DGLB.Input("animated_glb"),
                    io.Image.Input("portraits", tooltip="Front, right and left portrait, 1024 x 1024, lips closed. For long hair the three larger ones after them."),
                    Crops.Input("head_crops"), DEVICE, Glasses.Input("glasses", optional=True, tooltip="From Take Off Glasses.")],
            outputs=[Head.Output("head"), io.String.Output("report")],
        )

    @classmethod
    def validate_inputs(cls, device):
        return _problem() or True  # said before the run starts, not after the animation is made

    @classmethod
    def execute(cls, animated_glb, portraits, head_crops, device, glasses=(None,)):
        from .moving_head.pipeline import fit_head
        portraits, larger = _face_and_hair(portraits)
        models, portraits = _models(), _portraits(portraits, FACE_VIEWS)
        larger = larger and _portraits(larger, FACE_VIEWS)
        folder = Path(mkdtemp(prefix="merita_head_", dir=_temp()))  # kept: the cached head refers to it. ComfyUI empties temp when it starts
        (folder / "animated.glb").write_bytes(animated_glb[0].get_bytes())
        report = fit_head(folder / "animated.glb", folder, portraits, _detector(device[0]), models, head_crops[0].get("hair_length"), glasses[0])
        return io.NodeOutput({"folder": str(folder), "portraits": portraits, "larger": larger, "glasses": glasses[0]}, json.dumps(report, indent=1, default=float))


class MeRiTA_TakeOutLight(io.ComfyNode):
    """Optional: bypassed, the head and the tied portraits pass unchanged and nothing before it is made"""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MeRiTA_TakeOutLight", display_name="Take Out Light",
            description="Optional. Paint the face and the hair from portraits without shine and shadow, and give the skin of the moving face folds and pores that react to light. "
                        "Bypass this node and the group before it to paint from the portraits as they are.",
            category=CATEGORY, is_input_list=True,
            inputs=[Head.Input("head"), io.Image.Input("tied_portraits", tooltip="The portraits with the hair tied back: front, right, left."),
                    io.Image.Input("base_colours", tooltip="The portraits that went into Fit Face to Character as base colour maps, in the same order."),
                    io.Image.Input("tied_base_colours", tooltip="The portraits with the hair tied back as base colour maps, in the same order."),
                    io.Image.Input("normals", tooltip="Surface normal maps of the same portraits as base_colours: red to the right, green up, blue to the camera."),
                    io.Mask.Input("hair_masks", tooltip="Hair in the portraits.")],
            outputs=[Head.Output("head"), io.Image.Output("tied_portraits", is_output_list=True)],
        )

    @classmethod
    def execute(cls, head, tied_portraits, base_colours, tied_base_colours, normals, hair_masks):
        from .moving_head.pipeline import plain_portraits
        head, sets = head[0], []
        for images in (base_colours, tied_base_colours, normals):
            face, larger = _face_and_hair(images)
            sets.append([_views(face, FACE_VIEWS), larger and _views(larger, FACE_VIEWS)])
        hair, larger_hair = _face_and_hair(hair_masks)
        hair = _masks(hair, FACE_VIEWS)
        tied, larger_tied = _face_and_hair(tied_portraits)
        plain = lambda *a: plain_portraits(head["folder"], _models(), *a)
        portraits, tied = plain(head["portraits"], sets[0][0], hair), plain(_portraits(tied, FACE_VIEWS), sets[1][0])
        larger = head.get("larger")
        if larger:
            if not (sets[0][1] and larger_hair):
                raise ValueError("Long hair has six portraits: base_colours and hair_masks need all of them.")
            larger = plain_portraits(None, None, larger, sets[0][1], _masks(larger_hair, FACE_VIEWS))
        skin = {"portraits": head["portraits"], "normals": sets[2][0], "hair": hair}
        tied = [torch.from_numpy(tied[name].astype(np.float32) / 255)[None] for name in FACE_VIEWS]
        return io.NodeOutput({**head, "portraits": portraits, "larger": larger, "skin": skin}, [*tied, *(larger_tied or [])])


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
                    io.Image.Input("tied_portraits", tooltip="The same three portraits with the hair tied back: front, right, left."),
                    io.Boolean.Input("wrinkle_colour", default=False, optional=True, tooltip="Darken the wrinkles as they deepen. This uses the glTF extension KHR_animation_pointer: "
                                     "some programs, F3D for one, then play no animation at all. Off: the wrinkles are a little fainter, and the file is smaller.")],
            outputs=[io.File3DGLB.Output("animated_glb"), io.String.Output("report")],
        )

    @classmethod
    def execute(cls, head, face_motion, tied_portraits, wrinkle_colour=(False,)):
        from .moving_head.pipeline import make_face
        head, tied = head[0], _portraits(_face_and_hair(tied_portraits)[0], FACE_VIEWS)
        with TemporaryDirectory(prefix="merita_face_", dir=_temp()) as folder:
            out = Path(folder, "face.glb")
            report = make_face(head["folder"], folder, face_motion[0], head["portraits"], tied, _models(), out,
                               comfy.model_management.throw_exception_if_processing_interrupted, head.get("skin"), wrinkle_colour[0])
            data, report["glb_repairs"] = conform_glb(out.read_bytes())
        return io.NodeOutput(Types.File3D(BytesIO(data), file_format="glb"), json.dumps(report, indent=1, default=float))


class MeRiTA_PortraitHair(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MeRiTA_PortraitHair", display_name="Portrait Hair",
            description="Replace the lumpy generated hair with a smooth body that carries the hair of the portraits, with fine strands on top. Glasses are put on here too.",
            category=CATEGORY, is_input_list=True,
            inputs=[io.File3DGLB.Input("animated_glb", tooltip="From Build Moving Face."), Head.Input("head"), Crops.Input("head_crops"), io.Image.Input("back_portrait"),
                    io.Mask.Input("hair_masks", tooltip="Hair in the front, right and left portrait."), io.Mask.Input("ear_masks", tooltip="Ears in the front, right and left portrait."),
                    io.Mask.Input("back_hair_mask"), io.Mask.Input("back_ear_mask")],
            outputs=[io.File3DGLB.Output("animated_glb"), io.String.Output("report")],
        )

    @classmethod
    def execute(cls, animated_glb, head, head_crops, back_portrait, hair_masks, ear_masks, back_hair_mask, back_ear_mask):
        from .moving_head.pipeline import finish_glasses, make_hair
        head = head[0]
        portraits = {**(head.get("larger") or head["portraits"]), **_portraits(back_portrait, ("back",))}
        hair, ears = (_masks([*(_face_and_hair(masks)[1] or masks), *back], VIEWS) for masks, back in ((hair_masks, back_hair_mask), (ear_masks, back_ear_mask)))
        with TemporaryDirectory(prefix="merita_hair_", dir=_temp()) as folder:
            face, out = Path(folder, "face.glb"), Path(folder, "hair.glb")
            face.write_bytes(animated_glb[0].get_bytes())
            report = make_hair(face, head["folder"], portraits, head_crops[0], hair, ears, _models(), out, head["portraits"])
            if head.get("glasses"):
                report["glasses"] = finish_glasses(out, head["folder"], head["glasses"], _models())
            data, report["glb_repairs"] = conform_glb(out.read_bytes())
        return io.NodeOutput(Types.File3D(BytesIO(data), file_format="glb"), json.dumps(report, indent=1, default=float))


HEAD_NODES = [MeRiTA_HeadCrops, MeRiTA_TakeOffGlasses, MeRiTA_FitHead, MeRiTA_TakeOutLight, MeRiTA_FollowFace, MeRiTA_BuildFace, MeRiTA_PortraitHair]
