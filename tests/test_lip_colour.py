"""The corners of the mouth: a smooth colour on bare skin, hair where a beard grows."""
import importlib

import cv2
import numpy as np
import pytest

R = 1024
SKIN, LIP, GREY = np.array([0.76, 0.58, 0.47]), np.array([0.72, 0.42, 0.38]), np.array([0.36, 0.35, 0.35])


def flat_face():
    """A level face of 1 mm squares with a closed mouth 44 mm wide: what face.npz and groups.npz hold of it"""
    x, y = np.meshgrid(np.arange(-40, 41), np.arange(-32, 33))
    n = np.arange(x.size).reshape(x.shape)
    quads = np.stack((n[:-1, :-1], n[:-1, 1:], n[1:, 1:], n[1:, :-1]), -1).reshape(-1, 4)
    F = np.concatenate((quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]))
    x, y = x.ravel(), y.ravel()
    lips = (x / 23) ** 2 + (y / 8) ** 2 < 1
    sock = (y == 0) & (abs(x) < 20)
    v = np.stack((x, y, 0 * x), 1) * 1e-3
    uv = np.stack((x + 50, 50 - y), 1) / 100
    groups = dict(upper_lip=lips & (y > 0), lower_lip=lips & (y <= 0) & ~sock, skin_exterior=~sock, mouth_sock=sock)
    return dict(gw=v, F=F, Fp=F, tu=uv[F], s=1.0), groups


def picture(beard):
    """The photograph on it, with a flat grey patch at both corners that no portrait showed"""
    v, u = np.mgrid[:R, :R]
    x, y = (u + 0.5) / R * 100 - 50, 50 - (v + 0.5) / R * 100
    lips = (x / 23) ** 2 + (y / 8) ** 2 < 1
    if beard:
        n = cv2.GaussianBlur(np.random.default_rng(0).normal(0, 1, (R, R)), (0, 0), 1.5)
        skin = 0.45 + 0.13 * (n / n.std())[..., None] * np.ones(3)
    else:
        skin = np.broadcast_to(SKIN, (R, R, 3))
    im = np.where(lips[..., None], LIP, skin)
    patch = (np.hypot(abs(x) - 24, y) < 4) & (y > -1)
    im[patch] = GREY
    return np.clip(im, 0, 1).astype("f4"), lips, patch


@pytest.mark.parametrize("beard", [False, True])
def test_a_flat_patch_at_the_corner_takes_what_is_around_it(merita, beard):
    paint = importlib.import_module(f"{merita.__name__}.moving_head.lip_colour").paint
    im, lips, patch = picture(beard)
    out = paint(im.copy(), *flat_face())
    inner = cv2.erode((patch & ~lips).astype("u1"), np.ones((9, 9))) > 0
    if beard:
        assert out[inner].std() > 0.07  # hair, about as rough as around it (0.13)
    else:
        assert np.abs(out[inner] - SKIN).mean() < 0.06 and out[inner].std(0).max() < 0.06
    on_lip = cv2.erode((patch & lips).astype("u1"), np.ones((9, 9))) > 0
    red = (out[on_lip][:, 0] - out[on_lip][:, 1]).mean()
    assert red > 0.6 * (LIP[0] - LIP[1])
    v, u = np.mgrid[:R, :R]
    far = np.hypot(abs((u + 0.5) / R * 100 - 50) - 23, 50 - (v + 0.5) / R * 100) > 13
    assert np.abs(out - im)[far & ~lips].max() < 0.02  # the rest of the face keeps its picture
