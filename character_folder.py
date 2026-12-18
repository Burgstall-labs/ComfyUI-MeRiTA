"""Portable character folder: character.glb, front.png and character.json, written last and verified on load."""
from io import BytesIO
import hashlib
import json
import os
from pathlib import Path
import struct

import numpy as np
from PIL import Image

from .mhr_binding.glb import read_glb_bytes

FORMAT = "merita-character"
FORMAT_VERSION = 1
RECIPE = "pixal3d-hi3d1536-ultratex/1"
MANIFEST = "character.json"
FILES = {"glb": "character.glb", "front": "front.png"}
MAX_BYTES = {"manifest": 1 << 20, "glb": 1 << 30, "front": 64 << 20}
MAX_FRONT_SIDE = 8192
COORDINATES = {"handedness": "right", "up_axis": "+Y", "front_axis": "+Z", "units": "normalized_model_space"}


def _sha256(data):
    return hashlib.sha256(data).hexdigest()


def check_static_glb(data):
    """The GLB must be one self-contained, textured, unrigged mesh; nothing may point outside the file."""
    try:
        document, _ = read_glb_bytes(data, source=FILES["glb"])
    except (ValueError, struct.error, UnicodeDecodeError) as error:
        raise ValueError(f"character.glb is not a readable GLB: {error}") from error
    for group in ("buffers", "images"):
        for item in document.get(group, []):
            if "uri" in item and not str(item["uri"]).startswith("data:"):
                raise ValueError(f"character.glb refers to an external file in {group}; everything must be embedded.")
    if document.get("extensionsRequired"):
        raise ValueError(f"character.glb requires unsupported glTF extensions: {document['extensionsRequired']}")
    if document.get("skins") or document.get("animations"):
        raise ValueError("character.glb is already rigged; MeRiTA needs the static character.")
    primitives = [p for mesh in document.get("meshes", []) for p in mesh.get("primitives", [])]
    if not primitives or any(not {"POSITION", "TEXCOORD_0"} <= set(p.get("attributes", {})) for p in primitives) or not document.get("images"):
        raise ValueError("character.glb has no textured mesh with UVs.")


def png_bytes(front):
    """Lossless PNG of a float HxWx3 image that lies on the 8-bit grid."""
    pixels = np.rint(front * 255.).astype(np.uint8)
    if not np.array_equal(pixels.astype(np.float32) / 255., front.astype(np.float32)):
        raise ValueError("The front view must come unchanged from Split Character Sheet so it can be stored without loss.")
    stream = BytesIO()
    Image.fromarray(pixels, "RGB").save(stream, "PNG")
    return stream.getvalue()


def write_character(folder, glb, front, details):
    """Write a new character folder; the manifest goes last, so a folder without one is incomplete."""
    check_static_glb(glb)
    payload = {"glb": glb, "front": png_bytes(front)}
    folder = Path(folder)
    folder.mkdir(parents=True)
    for role, name in FILES.items():
        (folder / name).write_bytes(payload[role])
    manifest = {"format": FORMAT, "version": FORMAT_VERSION, "recipe": RECIPE, "coordinates": COORDINATES,
                "files": {role: {"path": name, "bytes": len(payload[role]), "sha256": _sha256(payload[role])} for role, name in FILES.items()},
                **details}
    partial = folder / (MANIFEST + ".partial")
    partial.write_text(json.dumps(manifest, indent=1, allow_nan=False))
    os.replace(partial, folder / MANIFEST)


def _read(folder, name, role):
    path = folder / name
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"{name} is missing from the character folder or is a link.")
    if path.stat().st_size > MAX_BYTES[role]:
        raise ValueError(f"{name} is larger than the {MAX_BYTES[role] >> 20} MB limit.")
    return path.read_bytes()


def read_character(manifest_path):
    """Verified (manifest, glb bytes, front HxWx3 float32) of a character folder."""
    folder = Path(manifest_path).parent
    try:
        manifest = json.loads(_read(folder, MANIFEST, "manifest"))
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise ValueError(f"character.json is not valid JSON: {error}") from error
    if not isinstance(manifest, dict) or manifest.get("format") != FORMAT:
        raise ValueError("character.json is not a MeRiTA character.")
    if manifest.get("version") != FORMAT_VERSION:
        raise ValueError(f"This character uses format version {manifest.get('version')}; this MeRiTA reads version {FORMAT_VERSION}.")
    if manifest.get("coordinates") != COORDINATES:
        raise ValueError("character.json declares an unsupported coordinate system.")
    entries, data = manifest.get("files"), {}
    for role, name in FILES.items():
        entry = entries.get(role) if isinstance(entries, dict) else None
        # fixed names: a manifest can never point outside its own folder
        if not isinstance(entry, dict) or entry.get("path") != name:
            raise ValueError(f"character.json must list {name} as its {role} file.")
        data[role] = _read(folder, name, role)
        if _sha256(data[role]) != entry.get("sha256"):
            raise ValueError(f"{name} does not match the checksum in character.json; it was changed or copied incompletely.")
    check_static_glb(data["glb"])
    with Image.open(BytesIO(data["front"]), formats=["PNG"]) as image:
        if image.mode != "RGB" or image.width != image.height or image.width > MAX_FRONT_SIDE:
            raise ValueError("front.png must be a square RGB image.")
        front = np.asarray(image).astype(np.float32) / 255.
    return manifest, data["glb"], front
