"""Nodes of the Generate stage: character sheet -> aligned, textured static character."""
from io import BytesIO
import json
import os
from pathlib import Path

from comfy_api.latest import Types, io
from comfy_extras.nodes_save_3d import mesh_item_to_glb_bytes
import folder_paths
import numpy as np
from PIL import Image
import torch
import trimesh

from .character_folder import MANIFEST, read_character, write_character
from .mesh_holes import fewest_holes
from .mhr_binding.refined_alignment import align_to_reference
from .moving_head import flat_uv
from .turnaround import VIEWS, frame_views, split_sheet

CATEGORY = "MeRiTA/Generate"
ATTEMPTS = 3  # at a refinement without holes
MODEL_INPUTS = ("bg_removal_name", "clip_name", "unet_name", "vae_name", "lora_name", "decoder_name")


def _single_trimesh(mesh):
    if len(mesh.vertices) != 1:
        raise ValueError("MeRiTA processes one mesh at a time.")
    n = mesh.vertices.shape[1] if mesh.vertex_counts is None else int(mesh.vertex_counts[0])
    m = mesh.faces.shape[1] if mesh.face_counts is None else int(mesh.face_counts[0])
    return trimesh.Trimesh(mesh.vertices[0, :n].cpu().numpy(), mesh.faces[0, :m].cpu().numpy(), process=False)


class MeRiTA_SplitCharacterSheet(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MeRiTA_SplitCharacterSheet", display_name="Split Character Sheet",
            description="Cut a 1x4 sheet (front, right side, back, left side) into four square views at native resolution.",
            category=CATEGORY,
            inputs=[io.Image.Input("sheet", tooltip="Four full-body figures side by side on a plain background. Arms about 55 degrees out, lips closed.")],
            outputs=[io.Image.Output(view) for view in VIEWS],
        )

    @classmethod
    def execute(cls, sheet):
        if len(sheet) != 1:
            raise ValueError("Load one character sheet, not a batch.")
        rgb = torch.round(sheet[0, ..., :3].cpu() * 255).to(torch.uint8).numpy()
        return io.NodeOutput(*[torch.from_numpy(view.astype(np.float32) / 255.)[None] for view in split_sheet(rgb)])


class MeRiTA_FrameCharacterViews(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MeRiTA_FrameCharacterViews", display_name="Frame Character Views",
            description="Place the four masked views on one shared canvas for Pixal3D multiview, and check the arm pose.",
            category=CATEGORY,
            inputs=[*[io.Image.Input(view) for view in VIEWS], *[io.Mask.Input(view + "_mask") for view in VIEWS],
                    io.Int.Input("canvas_size", default=1024, min=64, max=8192, advanced=True),
                    io.Int.Input("top_margin", default=104, min=0, max=8192, advanced=True)],
            outputs=[*[io.Image.Output(view) for view in VIEWS], io.String.Output("report")],
        )

    @classmethod
    def execute(cls, front, right, back, left, front_mask, right_mask, back_mask, left_mask, canvas_size, top_margin):
        views, report = frame_views([front, right, back, left], [front_mask, right_mask, back_mask, left_mask], canvas_size, top_margin)
        return io.NodeOutput(*views, json.dumps(report))


class _DirectPipeline:
    """Hi3D pipeline whose call voxelizes the mesh at the target resolution and runs only that pass."""

    def __init__(self, pipeline):
        self.__dict__["_pipeline"] = pipeline

    def __getattr__(self, name):
        return getattr(self._pipeline, name)

    def __setattr__(self, name, value):
        setattr(self._pipeline, name, value)

    def __call__(self, image, mesh, resolution, num_inference_steps, seed):
        # importable only after the Hi3D node pack has put its vendored source on sys.path
        from sparc3d.pipelines.sparc3d_pipeline import OUTPUT_RESOLUTIONS, PASS_BUDGETS, STRUCTURE_RESOLUTIONS
        from sparc3d.sparcubes.postprocess import validate_mesh
        rung = OUTPUT_RESOLUTIONS.index(resolution)
        coords = self._adaptive_voxelize(validate_mesh(mesh), STRUCTURE_RESOLUTIONS[rung], PASS_BUDGETS[rung])
        return self.refine_voxels(image, coords, STRUCTURE_RESOLUTIONS[rung], resolution, num_inference_steps=num_inference_steps, seed=seed)


class MeRiTA_Hi3DDirectRefine(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MeRiTA_Hi3DDirectRefine", display_name="Hi3D Direct Refine",
            description="Refine a coarse mesh with Hi3D in one pass at the target resolution, without the 512 and 1024 passes. If the surface comes back torn, it is made again with the next seed.",
            category=CATEGORY,
            inputs=[io.Custom("HI3D_MODEL").Input("model", tooltip="From the Hi3D model loader of Comfyui-Hi3d-T8."),
                    io.Image.Input("image"),
                    io.Mask.Input("background_mask", tooltip="White is background."),
                    io.Mesh.Input("mesh"),
                    io.Combo.Input("resolution", options=["512", "1024", "1536"], default="1536"),
                    io.Int.Input("steps", default=25, min=1, max=100),
                    io.Int.Input("seed", default=0, min=0, max=2**53 - 1, control_after_generate=False)],
            outputs=[io.Mesh.Output("refined_mesh"), io.String.Output("report")],
        )

    @classmethod
    def execute(cls, model, image, background_mask, mesh, resolution, steps, seed):
        rgba = Image.fromarray(np.rint(image[0, ..., :3].cpu().numpy() * 255).astype(np.uint8)).convert("RGBA")
        rgba.putalpha(Image.fromarray(np.rint((1 - background_mask[0].cpu().numpy().clip(0, 1)) * 255).astype(np.uint8)))
        load = model._load
        model._load = lambda progress, device: _DirectPipeline(load(progress, device))
        try:
            coarse = _single_trimesh(mesh)
            refined, report = fewest_holes(coarse, lambda k: model.refine(rgba, coarse, int(resolution), steps, k), range(seed, seed + ATTEMPTS))
        finally:
            del model._load
        vertices = torch.from_numpy(np.array(refined.vertices, dtype=np.float32))[None]
        faces = torch.from_numpy(np.array(refined.faces, dtype=np.int64))[None]
        return io.NodeOutput(Types.MESH(vertices=vertices, faces=faces), json.dumps({**report, "passes": "direct"}))


class MeRiTA_MeshToTrimesh(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MeRiTA_MeshToTrimesh", display_name="Mesh to UltraTex",
            description="Hand a ComfyUI mesh with UVs to UltraTex Prep.",
            category=CATEGORY,
            inputs=[io.Mesh.Input("mesh")],
            outputs=[io.Custom("TRIMESH").Output("trimesh")],
        )

    @classmethod
    def execute(cls, mesh):
        if len(mesh.vertices) != 1:
            raise ValueError("MeRiTA processes one mesh at a time.")
        return io.NodeOutput(trimesh.load(BytesIO(mesh_item_to_glb_bytes(mesh, 0)), file_type="glb", process=False))


def move_pressed_triangles(geometry):
    """Take the glints out of a textured trimesh, see flat_uv; -> how many triangles have been moved in the texture"""
    picture, uv = getattr(getattr(geometry.visual, "material", None), "baseColorTexture", None), getattr(geometry.visual, "uv", None)
    if picture is None or uv is None:
        return 0
    picture = np.asarray(picture.convert("RGB")).astype("f4") / 255
    uv, points = np.asarray(uv, float), np.asarray(geometry.vertices, float)
    faces, source = flat_uv.separate(uv, points, np.asarray(geometry.faces), picture.shape)
    down = uv[source] * [1, -1] + [0, 1]
    new, count = flat_uv.move(down, points[source], faces, picture)
    if count:
        moved, normals = (new != down).any(1), np.array(geometry.vertex_normals)[source]
        geometry.vertices, geometry.faces = points[source], faces
        geometry.vertex_normals = normals
        geometry.visual.uv = np.where(moved[:, None], new * [1, -1] + [0, 1], uv[source])
    return count


class MeRiTA_AlignTexturedMesh(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MeRiTA_AlignTexturedMesh", display_name="Align Textured Mesh",
            description="Move the refined, textured GLB back into the frame and scale of the coarse Pixal3D mesh.",
            category=CATEGORY,
            inputs=[io.Mesh.Input("reference_mesh", tooltip="The coarse mesh the refinement started from."),
                    io.File3DGLB.Input("textured_glb")],
            outputs=[io.File3DGLB.Output("aligned_glb"), io.String.Output("alignment")],
        )

    @classmethod
    def execute(cls, reference_mesh, textured_glb):
        scene = trimesh.load(BytesIO(textured_glb.get_bytes()), file_type="glb", process=False)
        geometry = list(scene.geometry.values())[0]
        moved = move_pressed_triangles(geometry)
        refined = trimesh.Trimesh(np.asarray(geometry.vertices, float), np.asarray(geometry.faces), process=False)
        matrix, cost = align_to_reference(_single_trimesh(reference_mesh), refined)
        scene.apply_transform(matrix)
        alignment = {"matrix": matrix.tolist(), "icp_cost": cost, "scale": float(np.cbrt(np.linalg.det(matrix[:3, :3]))), "applied_to_glb": True, "glints_removed": moved}
        return io.NodeOutput(Types.File3D(BytesIO(scene.export(file_type="glb")), file_format="glb"), json.dumps(alignment))


class MeRiTA_SaveCharacter(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MeRiTA_SaveCharacter", display_name="Save Character",
            description="Save a reusable character folder: the aligned textured mesh, the front view and a manifest with checksums.",
            category=CATEGORY,
            inputs=[io.File3DGLB.Input("character_glb"),
                    io.Image.Input("front", tooltip="The front view from Split Character Sheet."),
                    io.String.Input("alignment", force_input=True),
                    io.String.Input("filename_prefix", default="merita/character", tooltip="Keep it under merita/: Load Character lists that folder. Every run gets a new number.")],
            outputs=[io.File3DGLB.Output("character_glb", tooltip="Read back from the saved folder."),
                     io.Image.Output("front", tooltip="Read back from the saved folder."),
                     io.String.Output("character", tooltip="Name to pick in Load Character.")],
            hidden=[io.Hidden.prompt],
            is_output_node=True,
        )

    @classmethod
    def execute(cls, character_glb, front, alignment, filename_prefix):
        output = folder_paths.get_output_directory()
        parent, name, _, subfolder, _ = folder_paths.get_save_image_path(filename_prefix, output)
        taken = [int(p.name[len(name) + 1:]) for p in Path(parent).glob(name + "_*") if p.name[len(name) + 1:].isdigit()]
        folder = Path(parent) / f"{name}_{max(taken, default=0) + 1:05}"
        nodes = (cls.hidden.prompt or {}).values()
        models = sorted({os.path.basename(str(node["inputs"][key])) for node in nodes for key in MODEL_INPUTS if isinstance(node["inputs"].get(key), str)})
        write_character(folder, character_glb.get_bytes(), front[0].cpu().numpy(), {"alignment": json.loads(alignment), "models": models})
        _, glb, saved_front = read_character(folder / MANIFEST)
        return io.NodeOutput(Types.File3D(BytesIO(glb), file_format="glb"), torch.from_numpy(saved_front)[None],
                             f"{Path(subfolder, folder.name, MANIFEST).as_posix()} [output]")


GENERATE_NODES = [MeRiTA_SplitCharacterSheet, MeRiTA_FrameCharacterViews, MeRiTA_Hi3DDirectRefine, MeRiTA_MeshToTrimesh,
                  MeRiTA_AlignTexturedMesh, MeRiTA_SaveCharacter]
