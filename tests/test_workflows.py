import json
from pathlib import Path
import re

import pytest

WORKFLOWS = Path(__file__).parents[1] / "example_workflows"
NAMES = ("01_MeRiTA_Generate", "02_MeRiTA_Animate", "03_MeRiTA_Full", "04_MeRiTA_Animate_Head")
GENERATION_ONLY = re.compile(r"Pixal|Trellis|Hi3D|UltraTex|KSampler|UNETLoader|VAELoader|CLIPLoader|CLIPVision|BackgroundRemoval", re.I)


def api(name):
    return json.loads((WORKFLOWS / "api" / f"{name}_api.json").read_text())


def nodes_of(graph, class_type):
    return [n["inputs"] for n in graph.values() if n["class_type"] == class_type]


def shape(graph, skip=()):
    """The graph without node numbers: every node as its class, values and recursively its sources."""
    def expand(key):
        node = graph[key]
        if node["class_type"] in skip:
            return "character"
        return node["class_type"], tuple(sorted((k, (expand(v[0]), v[1]) if isinstance(v, list) else repr(v)) for k, v in node["inputs"].items()))
    return {expand(k) for k, n in graph.items() if n["class_type"] not in skip}


@pytest.mark.parametrize("name", NAMES)
def test_ui_and_api_files_hold_the_same_nodes(name):
    ui = json.loads((WORKFLOWS / f"{name}.json").read_text())
    used = [n for n in ui["nodes"] if n["mode"] == 0]
    assert sorted((str(n["id"]), n["type"]) for n in used if n["type"] != "MarkdownNote") == sorted((k, n["class_type"]) for k, n in api(name).items())
    # only the group that says so is saved bypassed, and all of it
    spots = [g["bounding"] for g in ui["groups"] if g["title"].startswith("OPTIONAL")]
    inside = lambda n: any(x <= n["pos"][0] < x + w and y <= n["pos"][1] < y + h for x, y, w, h in spots)
    assert len(spots) == (name == "04_MeRiTA_Animate_Head")
    assert {n["id"] for n in ui["nodes"] if n["mode"] == 4} == {n["id"] for n in ui["nodes"] if inside(n) and n["type"] != "MarkdownNote"}
    assert all(n["mode"] in (0, 4) for n in ui["nodes"])
    titles = [g["title"] for g in ui["groups"]]
    assert any(t.startswith("INPUT") for t in titles) and any(t.startswith("RESULT") for t in titles)


@pytest.mark.parametrize("name", NAMES)
def test_files_hold_no_local_paths(name):
    for path in (WORKFLOWS / f"{name}.json", WORKFLOWS / "api" / f"{name}_api.json"):
        assert not re.search(r"/home/|[A-Z]:\\\\|BodyTEX|https?://(?!docs\.comfy\.org)", path.read_text())


def test_the_head_workflow_says_how_to_check_the_portraits_and_names_the_licence():
    ui = json.loads((WORKFLOWS / "04_MeRiTA_Animate_Head.json").read_text())
    notes = [n for n in ui["nodes"] if n["type"] == "MarkdownNote"]
    group = next(g["bounding"] for g in ui["groups"] if g["title"].startswith("Portraits"))
    text = [n["widgets_values"][0] for n in notes if group[0] <= n["pos"][0] < group[0] + group[2]]
    assert len(text) == 1 and "Preview Image" in text[0] and "research" in text[0] and "seed" in text[0]


def test_the_optional_skin_group_runs_only_when_it_is_switched_on():
    """bypassed, a node hands on its first input of the same kind: the head and the tied portraits must stand first"""
    graph, ui = api("04_MeRiTA_Animate_Head"), json.loads((WORKFLOWS / "04_MeRiTA_Animate_Head.json").read_text())
    assert not [n for n in graph.values() if n["class_type"] == "MeRiTA_TakeOutLight" or "ideogram" in json.dumps(n["inputs"]).lower()]
    fit = next(k for k, n in graph.items() if n["class_type"] == "MeRiTA_FitHead")
    assert nodes_of(graph, "MeRiTA_BuildFace")[0]["head"] == nodes_of(graph, "MeRiTA_PortraitHair")[0]["head"] == [fit, 0]
    node = next(n for n in ui["nodes"] if n["type"] == "MeRiTA_TakeOutLight")
    first = {i["type"]: i["name"] for i in reversed(node["inputs"])}
    assert [first[o["type"]] for o in node["outputs"]] == ["head", "tied_portraits"]
    kinds = {n["type"] for n in ui["nodes"] if n["mode"] == 4}
    assert {"UNETLoader", "LoraLoaderModelOnly", "ReferenceMultiLatent", "Ideogram4Scheduler", "MeRiTA_TakeOutLight"} <= kinds
    assert any(n["type"] == "MarkdownNote" and "Ctrl+B" in n["widgets_values"][0] and "non-commercial" in n["widgets_values"][0] for n in ui["nodes"])


def test_the_readme_counts_the_nodes_right():
    root = WORKFLOWS.parent
    count = sum(len(re.findall(r"^class MeRiTA_\w+\(io\.ComfyNode\)", p.read_text(), re.M)) for p in root.glob("*_nodes.py"))
    assert f" {count} nodes that line up" in (root / "README.md").read_text()


def test_animate_needs_no_generation_node():
    assert not [n["class_type"] for n in api("02_MeRiTA_Animate").values() if GENERATION_ONLY.search(n["class_type"])]


def test_full_is_exactly_generate_plus_animate():
    full = api("03_MeRiTA_Full")
    character = ("MeRiTA_SaveCharacter", "MeRiTA_LoadCharacter")
    generate, animate = api("01_MeRiTA_Generate"), api("02_MeRiTA_Animate")
    assert len(full) == len(generate) + len(animate) - 1
    assert shape(full, character) == shape(generate, character) | shape(animate, character)
    assert nodes_of(full, "MeRiTA_SaveCharacter")[0].keys() == nodes_of(generate, "MeRiTA_SaveCharacter")[0].keys()


def test_the_video_frame_rate_drives_the_animation():
    for name in NAMES[1:]:
        graph = api(name)
        source = [k for k, n in graph.items() if n["class_type"] == "GetVideoComponents"][0]
        for node in ("MeRiTA_TPoseBridge", "MeRiTA_GroundMotion", "MeRiTA_BindCharacter", "MeRiTA_FollowFace"):
            assert all(inputs["fps"] == [source, 2] for inputs in nodes_of(graph, node)), node


def test_the_saved_front_view_is_the_split_view_and_the_saved_mesh_is_aligned():
    graph = api("01_MeRiTA_Generate")
    saved = nodes_of(graph, "MeRiTA_SaveCharacter")[0]
    assert graph[saved["front"][0]]["class_type"] == "MeRiTA_SplitCharacterSheet" and saved["front"][1] == 0
    assert graph[saved["character_glb"][0]]["class_type"] == "MeRiTA_AlignTexturedMesh" and saved["character_glb"][1] == 0


def test_recipe_seeds_and_steps():
    graph = api("01_MeRiTA_Generate")
    assert sorted((n["seed"], n["steps"], n["cfg"], n["scheduler"]) for n in nodes_of(graph, "KSampler")) == [
        (42, 12, 7.5, "simple"), (42, 20, 7.5, "normal"), (56, 12, 7.5, "normal")]
    refine, paint = nodes_of(graph, "MeRiTA_Hi3DDirectRefine")[0], nodes_of(graph, "UltraTexSampler")[0]
    assert (refine["resolution"], refine["steps"], refine["seed"]) == ("1536", 25, 0)
    assert (paint["resolution"], paint["steps"], paint["seed"], paint["guidance"]) == (2048, 25, 42, 2)
    assert nodes_of(graph, "Hi3DModelLoader")[0]["download_missing"] is False


def test_bridge_and_binding_share_the_rest_pose_with_fitted_arms():
    for name in NAMES[1:]:
        graph = api(name)
        bridge, bind = (nodes_of(graph, n)[0]["rest_pose_data"] for n in ("MeRiTA_TPoseBridge", "MeRiTA_BindCharacter"))
        assert bridge == bind and graph[bind[0]]["class_type"] == "MeRiTA_FitRestArms"
        assert nodes_of(graph, "MeRiTA_FitRestArms")[0]["character_glb"] == nodes_of(graph, "MeRiTA_BindCharacter")[0]["character_glb"]
        assert nodes_of(graph, "MeRiTA_FitRestArms")[0]["front"] == nodes_of(graph, "SAM3DBodyMod_DetectShape")[0]["image"]


def test_head_continues_from_the_unchanged_animate_workflow():
    animate, head = api("02_MeRiTA_Animate"), api("04_MeRiTA_Animate_Head")
    assert shape(animate) < shape(head)
    finish = [k for k, n in head.items() if n["class_type"] == "MeRiTA_FinishCharacter"][0]
    assert nodes_of(head, "MeRiTA_FitHead")[0]["animated_glb"] == [finish, 0]
    assert nodes_of(head, "MeRiTA_FollowFace")[0]["frames"] == nodes_of(head, "SAM3DBody_Predict")[0]["image"]


def test_head_uses_the_accepted_portrait_seeds():
    head = api("04_MeRiTA_Animate_Head")
    assert sorted((n["seed"], n["steps"], n["cfg"], n["sampler_name"], n["scheduler"]) for n in nodes_of(head, "KSampler")) == [(1, 25, 1, "euler", "simple")] * 2 + [(2, 25, 1, "euler", "simple")] * 2
    assert {(n["threshold"], n["refine_iterations"]) for n in nodes_of(head, "SAM3_Detect")} == {(0.4, 2)}


def test_everything_after_the_portraits_works_without_glasses():
    head = api("04_MeRiTA_Animate_Head")
    clean = next(k for k, n in head.items() if n["class_type"] == "MeRiTA_TakeOffGlasses")
    bare = head[head[clean]["inputs"]["bare_portraits"][0]]["inputs"]["samples"][0]
    portraits = head[clean]["inputs"]["portraits"]
    readers = {k for k, n in head.items() if portraits in n["inputs"].values()}
    ask = head[bare]["inputs"]["positive"][0]
    find = head[clean]["inputs"]["glasses_masks"][0]
    assert readers == {clean, ask, find} and "without glasses" in head[ask]["inputs"]["prompt"]
    assert head[head[find]["inputs"]["conditioning"][0]]["inputs"]["text"] == "glasses"
    fit = nodes_of(head, "MeRiTA_FitHead")[0]
    assert fit["portraits"] == [clean, 0] and fit["glasses"] == [clean, 1] and fit["head_crops"] == nodes_of(head, "MeRiTA_PortraitHair")[0]["head_crops"]


def test_small_holes_are_closed_before_the_texture_is_made():
    """Decimation leaves holes of single triangles; later they show as dark dots on the skin, and only here they still get their own place in the texture"""
    for name in ("01_MeRiTA_Generate", "03_MeRiTA_Full"):
        graph = api(name)
        smooth = graph[nodes_of(graph, "UnwrapMesh")[0]["mesh"][0]]
        close = graph[smooth["inputs"]["mesh"][0]]
        assert close["class_type"] == "FillHoles" and graph[close["inputs"]["mesh"][0]]["class_type"] == "DecimateMesh"
        assert close["inputs"]["fill_chains"] is False and close["inputs"]["max_perimeter"] == 0.03  # about 3 cm on a grown person: a cuff stays open
