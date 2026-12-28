"""The grin that places the upper teeth comes from the GNM model itself, not from a recording."""
import importlib
from pathlib import Path
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("cv2")


def test_the_grin_is_the_named_expressions_in_the_numbers_of_the_fit(merita, monkeypatch):
    pipeline = importlib.import_module(f"{merita.__name__}.moving_head.pipeline")
    rng = np.random.default_rng(3)
    basis = rng.normal(0, .01, (12, 200, 3)).astype("f4")
    names = [f"{name}_{side}" for name in pipeline.GRIN for side in "lr"] + ["jaw_drop"]
    mix = rng.normal(0, 1, (len(names), 12))  # every named expression is a mixture of the numbers of the fit
    models = {pipeline.gnm.SHAPE: SimpleNamespace(expression_basis=basis),
              pipeline.gnm.SHAPE_OPENXR: SimpleNamespace(expression_basis=np.einsum("nk,kva->nva", mix, basis), expression_names=names)}
    monkeypatch.setattr(pipeline.gnm, "shape", lambda folder, name=pipeline.gnm.SHAPE: models[name])
    amount = np.array([pipeline.GRIN[name.rsplit("_", 1)[0]] if name != "jaw_drop" else 0 for name in names])

    row = pipeline.grin("models")

    assert row.shape == (12,) and row.dtype == np.float32
    np.testing.assert_allclose(row, amount @ mix, atol=.02)


def test_the_package_holds_no_measured_data():
    """a face that was measured in a recording may not travel with the package"""
    root = Path(__file__).parents[1]
    listed = subprocess.run(["git", "ls-files"], cwd=root, capture_output=True, text=True)
    files = listed.stdout.split() if listed.returncode == 0 and listed.stdout else [p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file() and "__pycache__" not in p.parts]
    assert not [f for f in files if f.endswith((".npy", ".npz", ".pkl", ".pt", ".mp4", ".wav", ".glb"))]
