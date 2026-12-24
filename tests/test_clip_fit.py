"""The fit of the clip on a small made-up face: what the mouth shows inside counts too."""
import importlib
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("cv2")
MM = 1e-3
JAW, LIP, TONGUE = 0, 1, 350


def part(merita, name):
    return importlib.import_module(f"{merita.__name__}.moving_head.{name}")


@pytest.fixture
def face(merita, tmp_path, monkeypatch):
    """a curved patch of skin with lips, lower teeth and a tongue; the jaw takes the teeth and the tongue along, the lower lip can also move alone"""
    x, y = [a.ravel() for a in np.meshgrid(np.linspace(-60, 60, 13), np.linspace(-50, 70, 13))]
    skin = np.stack((x, y, 40 - (x**2 + y**2) / 150), 1)
    skin = skin[~((np.abs(x) < 25) & (np.abs(y + 25) < 9))]
    u = np.linspace(-22, 22, 12)
    lips = [np.stack((u, np.full(12, -25 + s), np.full(12, 36.0)), 1) for s in (0.3, -0.3)]
    outer = [np.stack((u, np.full(12, -25 + s), np.full(12, 38.0)), 1) for s in (8, -8)]
    teeth = np.stack((np.linspace(-15, 15, 7), np.full(7, -26.0), np.full(7, 30.0)), 1)
    a, b = [q.ravel() for q in np.meshgrid(np.linspace(-14, 14, 5), np.linspace(-10, 25, 6))]
    tongue = np.stack((a, np.full(30, -25.0), b), 1)
    eyes = np.array([[-31.0, 25, 30], [31, 25, 30]])
    names = ["skin", "upper", "lower", "upper_out", "lower_out", "teeth", "tongue", "eyes"]
    blocks = [skin, lips[0], lips[1], outer[0], outer[1], teeth, tongue, eyes]
    of = np.concatenate([[n] * len(q) for n, q in zip(names, blocks)])
    v = np.concatenate(blocks) * MM
    is_ = lambda *n: np.isin(of, n)
    outside = is_("skin", "upper", "lower", "upper_out", "lower_out")
    groups = dict(skin_exterior=outside, hockey_mask=outside, mouth_sock=is_("none"), upper_lip=is_("upper", "upper_out"), lower_lip=is_("lower", "lower_out"),
                  lower_teeth_and_gums=is_("teeth"), tongue=is_("tongue"), eyes=is_("eyes"), irises=is_("eyes"), left_eye=is_("eyes") & (v[:, 0] > 0), right_eye=is_("eyes") & (v[:, 0] < 0))
    basis = np.zeros((383, len(v), 3))
    chin = is_("skin") & (v[:, 1] < -30 * MM)
    basis[JAW, is_("lower", "lower_out", "teeth", "tongue")] = [0, -6 * MM, 0]
    basis[JAW, chin] = [0, -1 * MM, 0]
    basis[LIP, is_("lower", "lower_out")] = [0, -6 * MM, 0]
    basis[LIP, chin] = [0, -1 * MM, 0]
    basis[TONGUE, is_("tongue")] = [0, 5 * MM, 0]
    shape = lambda identity=None, expression=None: v + np.einsum("k,kna->na", expression, basis)
    model = type("Model", (), {"__call__": lambda self, i=None, e=None: v + (0 if e is None else np.einsum("k,kna->na", np.asarray(e, float), basis)), "template": v, "expression_basis": basis})()
    fit = part(merita, "clip_fit")
    monkeypatch.setattr(fit.gnm, "shape", lambda *a: model)
    monkeypatch.setattr(fit.gnm, "landmark_indices", lambda *a: np.arange(len(v)))
    np.savez(tmp_path / "groups.npz", **groups)
    np.savez(tmp_path / "photo_fit.npz", v=v, c0=v[outside].mean(0), D=2.0)
    size = 2000.0  # pixels per metre: a face of about 240 px

    def clip(rows, guess=0.0):
        rows = np.asarray(rows, float)
        c0 = v[outside].mean(0)
        xy = []
        for e in rows:
            w = shape(expression=e) - c0
            k = size / (1 - w[:, 2] / 2.0)
            xy.append(np.stack((w[:, 0] * k + 300, -w[:, 1] * k + 300), 1))
        return {"xy": np.array(xy), "sig": np.full((len(rows), len(v)), 1.0), "exp": np.full_like(rows, guess)}

    return SimpleNamespace(fit=fit, clip=clip, args=(str(tmp_path / "photo_fit.npz"), str(tmp_path / "groups.npz"), "models"), v=v, basis=basis, groups=groups)


def rows(jaw, tongue=None):
    e = np.zeros((len(jaw), 383))
    e[:, JAW] = jaw
    e[:, TONGUE] = 0 if tongue is None else tongue
    return e


def test_the_jaw_takes_the_lower_teeth_along(face):
    truth = rows([0, 0, 0, 0, 0, 1, 2, 3])
    out = face.fit.fit_clip(face.clip(truth), *face.args)
    teeth = np.einsum("tk,kna->tna", out["exp"] - truth, face.basis)[:, face.groups["lower_teeth_and_gums"], 1].mean(1) * 1000
    assert np.abs(teeth[5:]).max() < 0.6, f"the lower teeth of an open mouth are off by {teeth.round(1)} mm"
    lip = np.einsum("tk,kna->tna", out["exp"] - truth, face.basis)[:, face.groups["lower_lip"], 1].mean(1) * 1000
    assert np.abs(lip).max() < 0.3


def test_teeth_behind_closed_lips_do_not_count(face):
    clip = face.clip(rows([0] * 8))
    clip["xy"][6:, face.groups["lower_teeth_and_gums"], 1] += 20  # a guess of the detector, nobody sees them
    out = face.fit.fit_clip(clip, *face.args)
    assert np.abs(out["exp"][:, [JAW, LIP]]).max() < 0.05


def test_the_tongue_follows_the_clip(face):
    truth = rows([0, 0, 0, 0, 0, 2, 3, 3], [0, 0, 0, 0, 0, 0.5, 1, -1])
    clip = face.clip(truth)
    out = face.fit.fit_clip(clip, *face.args)
    tongue = face.fit.fit_tongue(clip, out["head"], out["exp"] * (np.arange(383) < 350), *face.args)
    assert tongue.shape == (8, 32)
    assert np.allclose(tongue[5:, 0], [0.5, 1, -1], atol=0.25)
    assert np.abs(tongue[:5]).max() < 0.1 and np.abs(tongue[:, 1:]).max() < 0.05


def test_a_tongue_nobody_sees_rests_where_the_detector_guesses(face):
    clip = face.clip(rows([0] * 6), guess=0.0)
    clip["exp"][:, TONGUE] = 0.4
    clip["xy"][:, face.groups["tongue"], 1] -= 20
    out = face.fit.fit_clip(clip, *face.args)
    tongue = face.fit.fit_tongue(clip, out["head"], out["exp"] * (np.arange(383) < 350), *face.args)
    assert np.allclose(tongue[:, 0], 0.4, atol=0.05)
