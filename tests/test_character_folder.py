from io import BytesIO
import json
import os
import shutil

import numpy as np
from PIL import Image
import pytest
import torch
import trimesh


def character_glb(shift=0., textured=True):
    mesh = trimesh.creation.box()
    mesh.vertices += shift
    if textured:
        material = trimesh.visual.material.PBRMaterial(baseColorTexture=Image.new("RGB", (8, 8), (200, 30, 10)))
        mesh.visual = trimesh.visual.TextureVisuals(uv=np.zeros((len(mesh.vertices), 2)), material=material)
    return trimesh.Scene(mesh).export(file_type="glb")


def front_view():
    pixels = np.random.default_rng(1).integers(0, 256, (64, 64, 3), np.uint8)
    return torch.from_numpy(pixels.astype(np.float32) / 255.)[None]


@pytest.fixture
def saved(merita, folders, monkeypatch):
    from comfy_api.latest import Types
    from types import SimpleNamespace
    node = merita.generate_nodes.MeRiTA_SaveCharacter
    prompt = {"1": {"inputs": {"unet_name": "pixal.safetensors", "model": ["2", 0]}}, "2": {"inputs": {"vae_name": "sub/vae.safetensors", "image": "/home/me/x.png"}}}
    monkeypatch.setattr(node, "hidden", SimpleNamespace(prompt=prompt), raising=False)
    glb, front = character_glb(), front_view()
    out = node.execute(Types.File3D(BytesIO(glb), file_format="glb"), front, json.dumps({"scale": 1.}), "merita/hero")
    return merita.animate_nodes.MeRiTA_LoadCharacter, folders / "output/merita/hero_00001", out.result, glb, front


def rewrite(folder, **changes):
    manifest = json.loads((folder / "character.json").read_text())
    manifest.update(changes)
    (folder / "character.json").write_text(json.dumps(manifest))


def test_round_trip_is_exact_and_portable(saved, folders):
    node, folder, (saved_glb, saved_front, name), glb, front = saved
    assert name == "merita/hero_00001/character.json [output]"
    assert name in node.define_schema().inputs[0].options
    shutil.copytree(folder, folders / "input/merita/moved")
    for character in (name, "merita/moved/character.json [input]", "merita/moved/character.json"):
        assert node.validate_inputs(character) is True
        loaded, loaded_front = node.execute(character).result
        assert loaded.get_bytes() == saved_glb.get_bytes() == glb
        assert torch.equal(loaded_front, front) and torch.equal(saved_front, front)
    text = (folder / "character.json").read_text()
    assert str(folders) not in text and "/home" not in text
    assert json.loads(text)["models"] == ["pixal.safetensors", "vae.safetensors"]


def test_every_save_gets_its_own_folder(saved, merita):
    from comfy_api.latest import Types
    _, folder, _, glb, front = saved
    out = merita.generate_nodes.MeRiTA_SaveCharacter.execute(Types.File3D(BytesIO(glb), file_format="glb"), front, "{}", "merita/hero").result
    assert out[2].startswith("merita/hero_00002/") and folder.is_dir()


def test_changed_files_are_rejected_and_invalidate_the_cache(saved):
    node, folder, (_, _, name), _, _ = saved
    before = node.fingerprint_inputs(name)
    (folder / "character.glb").write_bytes(character_glb(shift=.5))
    assert node.fingerprint_inputs(name) != before
    with pytest.raises(ValueError, match="character.glb does not match the checksum"):
        node.execute(name)


@pytest.mark.parametrize("damage, message", [
    (lambda f: (f / "front.png").unlink(), "front.png is missing"),
    (lambda f: rewrite(f, version=2), "format version 2"),
    (lambda f: rewrite(f, format="other"), "not a MeRiTA character"),
    (lambda f: rewrite(f, coordinates={"up_axis": "+Z"}), "coordinate system"),
    (lambda f: rewrite(f, files={"glb": {"path": "../../secret.glb"}, "front": {"path": "front.png"}}), "must list character.glb"),
    (lambda f: rewrite(f, files=[]), "must list character.glb"),
    (lambda f: (f / "character.json").write_text("{"), "not valid JSON"),
])
def test_broken_folders_are_explained(saved, damage, message):
    node, folder, (_, _, name), _, _ = saved
    damage(folder)
    with pytest.raises(ValueError, match=message):
        node.execute(name)


def test_links_and_paths_outside_comfyui_are_rejected(saved, folders):
    node, folder, (_, _, name), _, _ = saved
    outside = folders / "outside"
    shutil.copytree(folder, outside)
    os.symlink(outside, folders / "output/merita/linked")
    os.symlink(folder, folders / "output/merita/inner")
    for character in ("merita/linked/character.json [output]", "merita/inner/character.json [output]", "../outside/character.json [output]",
                      str(outside / "character.json"), "merita/hero_00001/../hero_00001/character.json [output]", "merita/hero_00001/front.png [output]",
                      "merita/none/character.json [output]"):
        assert node.validate_inputs(character) is not True, character
    (folder / "character.glb").unlink()
    os.symlink(outside / "character.glb", folder / "character.glb")
    with pytest.raises(ValueError, match="is a link"):
        node.execute(name)


def test_glb_must_be_static_textured_and_self_contained(merita):
    import struct
    check = merita.animate_nodes.read_character.__globals__["check_static_glb"]
    glb = character_glb()
    check(glb)
    with pytest.raises(ValueError, match="no textured mesh"):
        check(character_glb(textured=False))
    with pytest.raises(ValueError, match="not a readable GLB"):
        check(glb[:200])

    def edited(change):
        size = struct.unpack_from("<I", glb, 12)[0]
        document = json.loads(glb[20:20 + size])
        change(document)
        text = json.dumps(document).encode()
        text += b" " * (-len(text) % 4)
        rest = glb[20 + size:]
        return struct.pack("<4sII", b"glTF", 2, 20 + len(text) + len(rest)) + struct.pack("<II", len(text), 0x4E4F534A) + text + rest

    with pytest.raises(ValueError, match="external file"):
        check(edited(lambda d: d["images"][0].update(uri="file:///etc/passwd")))
    with pytest.raises(ValueError, match="already rigged"):
        check(edited(lambda d: d.update(animations=[{}])))
    with pytest.raises(ValueError, match="unsupported glTF extensions"):
        check(edited(lambda d: d.update(extensionsRequired=["X_remote"])))


def test_front_view_must_be_lossless(merita):
    png = merita.animate_nodes.read_character.__globals__["png_bytes"]
    with pytest.raises(ValueError, match="without loss"):
        png(np.full((8, 8, 3), .5001, np.float32))
