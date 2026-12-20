"""Build the three example workflows from one definition.

Generate and Animate are written once; Full joins them with two links. The UI files are saved by the real ComfyUI
frontend, so this needs a running ComfyUI with all node packs (CPU mode is enough) and playwright with Chromium.

usage: python scripts/build_workflows.py http://127.0.0.1:8188
"""
import json
from pathlib import Path
import sys

TARGET = Path(__file__).parents[1] / "example_workflows"
SHEET, VIDEO, CHARACTER = "character_sheet.png", "motion.mp4", "merita/character_00001/character.json [output]"
VIEWS = ("front", "right", "back", "left")


def generate():
    """Node name -> (class, inputs, title, column, row) for sheet -> saved character."""
    sampler = {"sampler_name": "euler", "scheduler": "normal", "denoise": 1.0}
    nodes = {
        "sheet": ("LoadImage", {"image": SHEET}, "1. Character sheet (front, right, back, left)", "input"),
        "split": ("MeRiTA_SplitCharacterSheet", {"sheet": ["sheet", 0]}, None, "views"),
        "bg_model": ("LoadBackgroundRemovalModel", {"bg_removal_name": "birefnet.safetensors"}, None, "views"),
        **{f"mask_{v}": ("RemoveBackground", {"bg_removal_model": ["bg_model", 0], "image": ["split", i]}, f"Mask {v}", "views") for i, v in enumerate(VIEWS)},
        "frame": ("MeRiTA_FrameCharacterViews", {**{v: ["split", i] for i, v in enumerate(VIEWS)}, **{v + "_mask": [f"mask_{v}", 0] for v in VIEWS},
                                                 "canvas_size": 1024, "top_margin": 104}, None, "views"),
        "background": ("InvertMask", {"mask": ["mask_front", 0]}, "Front background mask", "views"),
        # coarse shape
        "dino": ("CLIPVisionLoader", {"clip_name": "dino_v3_L_naf_fp32.safetensors"}, None, "pixal"),
        "pixal": ("UNETLoader", {"unet_name": "pixal3d_multiview_int8_convrot.safetensors", "weight_dtype": "default"}, None, "pixal"),
        "shape_vae": ("VAELoader", {"vae_name": "trellis_2_shape_vae_bf16.safetensors"}, None, "pixal"),
        "cond": ("Pixal3DMultiViewConditioning", {"clip_vision_model": ["dino", 0], "fov": 20.0, **{v: ["frame", i] for i, v in enumerate(VIEWS)}}, None, "pixal"),
        "cfg_a": ("CFGOverride", {"model": ["pixal", 0], "cfg": 1.0, "start_percent": 0.667, "end_percent": 1.0}, None, "pixal"),
        "rescale_a": ("RescaleCFG", {"model": ["cfg_a", 0], "multiplier": 0.7}, None, "pixal"),
        "shift": ("ModelSamplingSD3", {"model": ["rescale_a", 0], "shift": 5.0}, None, "pixal"),
        "cfg_b": ("CFGOverride", {"model": ["pixal", 0], "cfg": 1.0, "start_percent": 0.769, "end_percent": 1.0}, None, "pixal"),
        "rescale_b": ("RescaleCFG", {"model": ["cfg_b", 0], "multiplier": 0.5}, None, "pixal"),
        "latent": ("EmptyTrellis2LatentStructure", {"batch_size": 1}, None, "pixal"),
        "s_structure": ("KSampler", {"model": ["shift", 0], "positive": ["cond", 0], "negative": ["cond", 1], "latent_image": ["latent", 0],
                                     "seed": 56, "steps": 12, "cfg": 7.5, **sampler}, "Sample structure", "pixal"),
        "structure": ("VaeDecodeStructureTrellis2", {"samples": ["s_structure", 0], "vae": ["shape_vae", 0], "resolution": "32"}, None, "pixal"),
        "shape_stage": ("Trellis2ShapeStage", {"positive": ["cond", 0], "negative": ["cond", 1], "voxel": ["structure", 0]}, None, "pixal"),
        "s_shape": ("KSampler", {"model": ["rescale_b", 0], "positive": ["shape_stage", 0], "negative": ["shape_stage", 1], "latent_image": ["shape_stage", 2],
                                 "seed": 42, "steps": 20, "cfg": 7.5, **sampler}, "Sample shape", "pixal"),
        "upsample": ("Trellis2UpsampleStage", {"positive": ["shape_stage", 0], "negative": ["shape_stage", 1], "shape_latent": ["s_shape", 0],
                                               "vae": ["shape_vae", 0], "target_resolution": 1536}, None, "pixal"),
        "s_fine": ("KSampler", {"model": ["rescale_b", 0], "positive": ["upsample", 0], "negative": ["upsample", 1], "latent_image": ["upsample", 2],
                                "seed": 42, "steps": 12, "cfg": 7.5, **sampler, "scheduler": "simple"}, "Sample fine shape", "pixal"),
        "shape": ("VaeDecodeShapeTrellis", {"samples": ["s_fine", 0], "vae": ["shape_vae", 0]}, None, "pixal"),
        "mesh_info": ("GetMeshInfo", {"mesh": ["shape", 0]}, None, "pixal"),
        "remesh": ("RemeshMesh", {"mesh": ["mesh_info", 0], "resolution": 768, "sign_mode": "udf", "sign_mode.qef": False,
                                  "sign_mode.drop_inverted_components": False, "sign_mode.drop_enclosed_components": False, "band": 1.0, "project_back": 0.0,
                                  "fix_poles": False, "smooth_iters": 20, "drop_small_components": 0.01, "precluster_max_verts": 20000000}, None, "pixal"),
        "coarse": ("DecimateMesh", {"mesh": ["remesh", 0], "target_face_count": 700000, "placement_mode": "midpoint"}, "Coarse mesh", "pixal"),
        # detail
        "hi3d": ("Hi3DModelLoader", {"model_root": "", "cpu_offload": True, "attention": "sdpa", "keep_model_loaded": False, "download_missing": False}, "Hi3D model loader", "detail"),
        "refine": ("MeRiTA_Hi3DDirectRefine", {"model": ["hi3d", 0], "image": ["split", 0], "background_mask": ["background", 0], "mesh": ["coarse", 0],
                                               "resolution": "1536", "steps": 25, "seed": 0}, None, "detail"),
        "decimate": ("DecimateMesh", {"mesh": ["refine", 0], "target_face_count": 700000, "placement_mode": "midpoint"}, None, "detail"),
        "normals": ("MeshSmoothNormals", {"mesh": ["decimate", 0], "crease_angle": 180.0}, None, "detail"),
        "unwrap": ("UnwrapMesh", {"mesh": ["normals", 0], "segmenter": "pec", "resolution": 4096, "padding": 1, "weld_distance": 0.0}, None, "detail"),
        # texture
        "flux": ("UNETLoader", {"unet_name": "flux-2-klein-base-9b-fp8.safetensors", "weight_dtype": "default"}, None, "texture"),
        "lora": ("UltraTexLoraLoader", {"model": ["flux", 0], "lora_name": "ultratex_flux2.safetensors", "strength": 1.0}, None, "texture"),
        "flux_vae": ("VAELoader", {"vae_name": "flux2-vae.safetensors"}, None, "texture"),
        "decoder": ("UltraTexForegroundDecoder", {"vae": ["flux_vae", 0], "decoder_name": "ultratex_flux2_decoder.pt"}, None, "texture"),
        "clip": ("CLIPLoader", {"clip_name": "qwen_3_8b_fp8mixed.safetensors", "type": "flux2", "device": "default"}, None, "texture"),
        "prompt": ("CLIPTextEncode", {"clip": ["clip", 0], "text": ""}, "Empty prompt (leave empty)", "texture"),
        "to_trimesh": ("MeRiTA_MeshToTrimesh", {"mesh": ["unwrap", 0]}, None, "texture"),
        "prep": ("UltraTexPrep", {"reference_image": ["split", 0], "reference_mask": ["background", 0], "mesh_path": "", "render_size": 4096, "atlas_size": 4096,
                                  "uv_mode": "keep_existing", "reference_alignment": "fit_front_silhouette", "mask_meaning": "background (LoadImage)",
                                  "trimesh": ["to_trimesh", 0]}, None, "texture"),
        "paint": ("UltraTexSampler", {"model": ["lora", 0], "vae": ["decoder", 0], "positive": ["prompt", 0], "prep": ["prep", 0], "resolution": 2048, "steps": 25,
                                      "seed": 42, "guidance": 2.0, "drop_background_tokens": True, "attention": "ultratex_sparse"}, None, "texture"),
        "bake": ("UltraTexBake", {"prep": ["prep", 0], "albedo_views": ["paint", 0], "texture_size": 4096, "filename_prefix": "merita/textured",
                                  "view_weight_power": 4.0, "best_view_mix": 0.5, "edge_feather_px": 6.0}, None, "texture"),
        # reusable character
        "align": ("MeRiTA_AlignTexturedMesh", {"reference_mesh": ["coarse", 0], "textured_glb": ["bake", 4]}, None, "save"),
        "character": ("MeRiTA_SaveCharacter", {"character_glb": ["align", 0], "front": ["split", 0], "alignment": ["align", 1],
                                               "filename_prefix": "merita/character"}, "RESULT: reusable character folder", "save"),
    }
    return nodes


def animate(character):
    """Saved character + motion video -> animated GLB. `character` is the node holding character_glb (0) and front (1)."""
    return {
        "video": ("LoadVideo", {"file": VIDEO}, "Motion video (one person, full body)", "input_motion"),
        "frames": ("GetVideoComponents", {"video": ["video", 0]}, None, "motion"),
        "body": ("SAM3DBody_Loader", {"model_file": "sam_3d_body_dinov3_int8_convrot.safetensors"}, None, "motion"),
        "rest": ("SAM3DBodyMod_DetectShape", {"sam3d_body_model": ["body", 0], "image": [character, 1], "preset": "real_human", "person_index": 0, "fit_strength": 1.0,
                                              "fit_iterations": 24, "fov": 0.0, "batch_size": 16, "mask_polarity": "auto", "auto_mask_threshold": 0.08,
                                              "recognition_exaggeration": 1.0}, "Body shape and rest pose from the front view", "motion"),
        "predict": ("SAM3DBody_Predict", {"sam3d_body_model": ["body", 0], "image": ["frames", 0], "run_hand_refinement": True, "fov": 0.0, "batch_size": 64}, None, "motion"),
        "shape_motion": ("SAM3DBodyMod_ApplyShape", {"sam3d_body_model": ["body", 0], "mhr_pose_data": ["predict", 0], "shape_profile": ["rest", 0], "shape_strength": 1.0,
                                                     "proportion_strength": 1.0, "person_index": -1, "anchor": "pelvis", "batch_size": 16}, None, "motion"),
        "smooth": ("SAM3DBody_Smooth", {"mhr_pose_data": ["shape_motion", 0], "strength": 1.0, "method": "gaussian", "window": 7, "rotation_threshold_degrees": 30.0}, None, "motion"),
        "level": ("MeRiTA_LevelPoseToGravity", {"sam3d_body_model": ["body", 0], "pose_data": ["smooth", 0], "reference": "clip_median"}, None, "motion"),
        "rest_arms": ("MeRiTA_FitRestArms", {"character_glb": [character, 0], "sam3d_body_model": ["body", 0], "rest_pose_data": ["rest", 1], "front": [character, 1]}, None, "motion"),
        "bridge": ("MeRiTA_TPoseBridge", {"sam3d_body_model": ["body", 0], "rest_pose_data": ["rest_arms", 0], "motion_pose_data": ["level", 0], "hold_frames": 12, "bridge_frames": 24}, None, "motion"),
        "ground": ("MeRiTA_GroundMotion", {"pose_data": ["bridge", 0], "fps": ["frames", 2], "strength": "safe_auto"}, None, "motion"),
        "bind": ("MeRiTA_BindCharacter", {"character_glb": [character, 0], "sam3d_body_model": ["body", 0], "rest_pose_data": ["rest_arms", 0],
                                          "motion_pose_data": ["ground", 0], "fps": ["frames", 2]}, None, "rig"),
        "finish": ("MeRiTA_FinishCharacter", {"animated_glb": ["bind", 0], "contact_ik": True, "neck_blend": True, "hem_fix": True, "arm_clearance": True, "eyelid_relax": True,
                                              "filename_prefix": "merita/animated"}, "RESULT: animated GLB", "rig"),
    }


def workflows():
    load = {"character": ("MeRiTA_LoadCharacter", {"character": CHARACTER}, "Saved character", "input_motion")}
    return {"01_MeRiTA_Generate": generate(), "02_MeRiTA_Animate": {**load, **animate("character")},
            "03_MeRiTA_Full": {**generate(), **animate("character")}}


GROUPS = {"input": "INPUT: character sheet", "views": "Views and masks", "pixal": "Coarse shape (Pixal3D)", "detail": "Surface detail (Hi3D)",
          "texture": "Texture (UltraTex)", "save": "RESULT: reusable character", "input_motion": "INPUT: motion", "motion": "Motion (SAM 3D Body)",
          "rig": "RESULT: rig and animation"}
COLUMNS = {"input": 1, "views": 2, "pixal": 5, "detail": 1, "texture": 3, "save": 1, "input_motion": 1, "motion": 3, "rig": 1}


def api_graph(nodes):
    ids = {name: str(i + 1) for i, name in enumerate(nodes)}
    return {ids[name]: {"class_type": cls, "inputs": {k: [ids[v[0]], v[1]] if isinstance(v, list) else v for k, v in inputs.items()},
                        "_meta": {"title": title or cls}} for name, (cls, inputs, title, _) in nodes.items()}


ARRANGE = """async ([api, plan, notes]) => {
  await window.app.loadApiJson(api, 'merita');
  await new Promise(r => setTimeout(r, 500));
  const graph = window.app.graph, G = window.LiteGraph;
  let x = 0, row = 0, lowest = 0;
  for (const {title, columns, nodes} of plan) {
    if (title === 'INPUT: motion' && x) { x = 0; row = lowest + 100; }
    let per = Math.ceil(nodes.length / columns), width = 0, bottom = 0, left = x + 20;
    const note = notes[title];
    let top = row + 60;
    if (note) {
      const n = G.createNode('MarkdownNote'); graph.add(n);
      n.widgets[0].value = note.text; n.pos = [left, top]; n.size = [note.width, note.height]; n.title = 'Read me';
      top += note.height + 60; width = note.width; bottom = top;
    }
    let cx = left;
    for (let c = 0; c < columns; c++) {
      let y = top, w = 0;
      for (const [id, name] of nodes.slice(c * per, (c + 1) * per)) {
        const n = graph.getNodeById(id);
        if (name) n.title = name;
        n.setSize([Math.max(340, n.computeSize()[0]), Math.max(n.computeSize()[1], n.size[1])]);
        n.pos = [cx, y]; y += n.size[1] + 60; w = Math.max(w, n.size[0]); bottom = Math.max(bottom, y);
      }
      cx += w + 40;
    }
    width = Math.max(width, cx - 40 - left);
    const g = new G.LGraphGroup(title); g.pos = [x, row]; g.size = [width + 40, bottom - 20 - row]; lowest = Math.max(lowest, bottom); graph.add(g);
    x += width + 100;
  }
  const ui = graph.serialize();
  ui.extra = {};
  return [ui, (await window.app.graphToPrompt()).output];
}"""
RELOAD = "async (ui) => { await window.app.loadGraphData(ui); await new Promise(r => setTimeout(r, 500)); return [window.app.graph.serialize(), (await window.app.graphToPrompt()).output]; }"
NOTES = {
    "INPUT: character sheet": {"width": 420, "height": 330, "text": "## Character sheet\nOne image, four full-body figures side by side on a plain light background:\n\n**front · right side · back · left side**\n\n"
        "- *Right side* means the character's right side: the nose points to the **right** edge of the image.\n- *Left side*: the nose points to the **left**.\n"
        "- Arms about 55° out from the body, fingers apart, lips closed.\n- The same pose in all four views, with empty background between the figures."},
    "INPUT: motion": {"width": 420, "height": 230, "text": "## Motion\nOne person, whole body and feet in view, one uncut shot.\n\nThe animation keeps the video's frame rate and speed. "
        "It starts with 12 frames of rest pose and 24 frames of transition."},
}


def comparable(prompt):
    return {k: (n["class_type"], n["inputs"]) for k, n in prompt.items()}


def defaults(info):
    found = {}
    for section in ("required", "optional"):
        for name, spec in info["input"].get(section, {}).items():
            options = spec[1] if len(spec) > 1 else {}
            found[name] = options.get("default", spec[0][0] if isinstance(spec[0], list) and spec[0] else None)
    return found


def with_defaults(api, prompt, object_info):
    """The frontend's prompt, after checking that it only added inputs this script left at the node's default."""
    if set(api) != set(prompt):
        raise SystemExit(f"the frontend changed the nodes: {set(api) ^ set(prompt)}")
    for key, node in api.items():
        saved, default = prompt[key]["inputs"], defaults(object_info[node["class_type"]])
        wrong = {k: (v, saved.get(k)) for k, v in node["inputs"].items() if k not in saved or saved[k] != v}
        wrong |= {k: ("default", v) for k, v in saved.items() if k not in node["inputs"] and (k not in default or v != default[k])}
        if wrong or prompt[key]["class_type"] != node["class_type"]:
            raise SystemExit(f"{node['class_type']}: the frontend changed the inputs (expected, saved): {wrong}")
    return {key: {"class_type": n["class_type"], "inputs": prompt[key]["inputs"], "_meta": n["_meta"]} for key, n in api.items()}


def main(server):
    from playwright.sync_api import sync_playwright
    TARGET.mkdir(exist_ok=True)
    (TARGET / "api").mkdir(exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(args=["--disable-gpu"])
        page = browser.new_page(viewport={"width": 1600, "height": 900})
        page.goto(server)
        page.wait_for_function("!!(window.app?.graph && window.LiteGraph?.registered_node_types?.MeRiTA_SaveCharacter)", timeout=120_000)
        object_info = page.evaluate("async () => (await fetch('/object_info')).json()")
        for name, nodes in workflows().items():
            api = api_graph(nodes)
            ids = {key: i + 1 for i, key in enumerate(nodes)}
            plan = [{"title": title, "columns": COLUMNS[group], "nodes": [[ids[k], n[2]] for k, n in nodes.items() if n[3] == group]}
                    for group, title in GROUPS.items() if any(n[3] == group for n in nodes.values())]
            ui, prompt = page.evaluate(ARRANGE, [api, plan, NOTES])
            api = with_defaults(api, prompt, object_info)
            again, reloaded = page.evaluate(RELOAD, ui)
            if comparable(reloaded) != comparable(api) or len(again["nodes"]) != len(ui["nodes"]) or len(again["groups"]) != len(ui["groups"]):
                raise SystemExit(f"{name}: save and reload changed the graph")
            (TARGET / f"{name}.json").write_text(json.dumps(ui, indent=1, ensure_ascii=False) + "\n")
            (TARGET / "api" / f"{name}_api.json").write_text(json.dumps(api, indent=1, ensure_ascii=False) + "\n")
            print(name, len(api), "nodes")
        browser.close()


if __name__ == "__main__":
    main(sys.argv[1])
