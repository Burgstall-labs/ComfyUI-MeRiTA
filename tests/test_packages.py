import ast
from pathlib import Path
import re
import sys

ROOT = Path(__file__).parents[1]
COMFYUI = {"comfy", "comfy_api", "comfy_extras", "folder_paths", "torch", "sparc3d"}  # comes with ComfyUI or with the node pack that is named in the README
NAMES = {"Pillow": "PIL", "opencv-python-headless": "cv2", "ai-edge-litert": "ai_edge_litert"}


def _needed(tree):
    """packages without which the module cannot be loaded or a function fails; an import in a try block has a way out"""
    for node in tree if isinstance(tree, list) else tree.body:
        if isinstance(node, ast.Import):
            yield from (alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and not node.level:
            yield node.module.split(".")[0]
        elif not isinstance(node, ast.Try) and hasattr(node, "body") and isinstance(node.body, list):
            yield from _needed(node.body + getattr(node, "orelse", []))


def test_every_package_that_is_needed_is_named_in_the_install_steps():
    """A package that only happens to be on the developer's machine stops everyone else"""
    steps = (ROOT / "requirements.txt").read_text() + " ".join(re.findall(r"pip install (.+)", (ROOT / "README.md").read_text()))
    named = {NAMES.get(name, name) for name in re.findall(r"[A-Za-z][\w-]*", steps)} | COMFYUI | sys.stdlib_module_names
    files = [*ROOT.glob("*.py"), *(ROOT / "mhr_binding").rglob("*.py"), *(ROOT / "moving_head").rglob("*.py")]
    assert {(str(file.relative_to(ROOT)), name) for file in files for name in _needed(ast.parse(file.read_text())) if name not in named} == set()


def test_every_package_that_helps_is_named_too():
    """Without threadpoolctl the face motion took a quarter of an hour instead of seconds, and nothing said so"""
    text = (ROOT / "README.md").read_text() + (ROOT / "requirements.txt").read_text()
    named = {NAMES.get(name, name) for name in re.findall(r"[A-Za-z][\w-]*", text)} | COMFYUI | sys.stdlib_module_names
    files = [*ROOT.glob("*.py"), *(ROOT / "mhr_binding").rglob("*.py"), *(ROOT / "moving_head").rglob("*.py")]
    tries = [(file, node) for file in files for node in ast.walk(ast.parse(file.read_text())) if isinstance(node, ast.Try)]
    assert {(file.name, name) for file, node in tries for name in _needed(node.body) if name not in named} == set()
