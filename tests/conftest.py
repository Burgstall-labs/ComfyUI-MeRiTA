"""Load the package the way ComfyUI does. Needs COMFYUI_PATH or an install under custom_nodes."""
import importlib.util
import os
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
COMFY = Path(os.environ.get("COMFYUI_PATH", ROOT.parents[1]))
PACKAGE = "merita_package"


@pytest.fixture(scope="session")
def merita():
    if not (COMFY / "comfy_api").is_dir():
        pytest.skip("set COMFYUI_PATH to run the node tests")
    sys.path.insert(0, str(COMFY))
    import comfy.options
    comfy.options.enable_args_parsing()
    sys.argv = sys.argv[:1] + ["--cpu"]
    spec = importlib.util.spec_from_file_location(PACKAGE, ROOT / "__init__.py", submodule_search_locations=[str(ROOT)])
    package = importlib.util.module_from_spec(spec)
    sys.modules[PACKAGE] = package
    spec.loader.exec_module(package)
    assert not any("BodyTEX" in str(getattr(m, "__file__", "")) for m in list(sys.modules.values()))
    return package


@pytest.fixture
def folders(merita, tmp_path, monkeypatch):
    import folder_paths
    for name in ("input", "output", "temp"):
        (tmp_path / name).mkdir()
        monkeypatch.setattr(folder_paths, f"{name}_directory", str(tmp_path / name))
    return tmp_path
