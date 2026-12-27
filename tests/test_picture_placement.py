from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation
import trimesh

from mhr_binding.picture_placement import place_by_picture, place_character

FOCAL, SIZE, CAM_T = 700., 480, np.array((.05, .9, 3.))


def _parts():
    return [trimesh.creation.box(extents, trimesh.transformations.translation_matrix(center))
             for extents, center in (((.5, .9, .25), (0., 1.1, 0.)), ((1.5, .12, .12), (0., 1.4, 0.)), ((.2, .25, .2), (0., 1.67, 0.)),
                                     ((.16, .7, .16), (-.15, .35, 0.)), ((.16, .7, .16), (.15, .35, 0.)))]


def _figure():
    """A dense body with outstretched arms, 1.8 m tall, in the MHR frame."""
    return np.concatenate([trimesh.sample.sample_surface(part, 40_000, seed=0)[0] for part in _parts()])


def _pixels(points):
    view = points * (1., -1., -1.) + CAM_T
    return np.array((SIZE / 2, SIZE / 2)) + FOCAL * view[:, :2] / view[:, 2:]


def _person():
    joint = np.array((0., 1., 0.))
    return {"focal_length": np.array([FOCAL]), "pred_cam_t": CAM_T, "pred_keypoints_3d": (joint * (1., -1., -1.))[None], "pred_keypoints_2d": _pixels(joint[None])}


def _picture(points):
    picture = np.full((SIZE, SIZE, 3), .95, np.float32)
    x, y = np.rint(_pixels(points)).astype(int).T
    picture[y, x] = (.4, .1, .1)
    return picture


def test_a_character_fitted_too_small_and_too_low_is_put_back_on_its_picture():
    truth = _figure()
    shrunk = .91 * truth + (.01, .03, .02)

    matrix, report = place_by_picture(shrunk, _person(), _picture(truth))

    placed = shrunk @ matrix[:3, :3].T + matrix[:3, 3]
    assert report["status"] == "placed" and report["overlap"][1] > .97 > report["overlap"][0]
    np.testing.assert_allclose(np.ptp(placed[:, 1]), np.ptp(truth[:, 1]), atol=.015)
    np.testing.assert_allclose(placed[:, 1].max(), truth[:, 1].max(), atol=.012)
    np.testing.assert_allclose(placed[:, :2].mean(0), truth[:, :2].mean(0), atol=.012)


def test_a_character_shrunk_by_very_big_hair_is_put_back_on_its_picture():
    """Hair as wide as the shoulders shrinks the surface fit by a quarter; the picture still shows the right size"""
    hair = trimesh.sample.sample_surface(trimesh.creation.icosphere(subdivisions=3, radius=.24).apply_translation((0., 1.72, 0.)), 40_000, seed=0)[0]
    truth = np.concatenate((_figure(), hair))
    shrunk = .75 * truth + (.01, .23, .02)

    matrix, report = place_by_picture(shrunk, _person(), _picture(truth))

    placed = shrunk @ matrix[:3, :3].T + matrix[:3, 3]
    assert report["status"] == "placed" and report["overlap"][1] > .97
    np.testing.assert_allclose(np.ptp(placed[:, 1]), np.ptp(truth[:, 1]), atol=.015)
    np.testing.assert_allclose(placed[:, 1].max(), truth[:, 1].max(), atol=.012)


def test_a_character_that_leans_because_of_its_hair_stands_like_its_body_again():
    """A character that was fitted too small leans to fill the body: 5 degrees with hair as wide as the shoulders"""
    body = trimesh.util.concatenate(_parts())
    source = SimpleNamespace(posed_vertices=np.asarray(body.vertices), faces=np.asarray(body.faces), height=np.ptp(body.vertices[:, 1]))
    hair = trimesh.sample.sample_surface(trimesh.creation.icosphere(subdivisions=3, radius=.24).apply_translation((0., 1.72, 0.)), 40_000, seed=0)[0]
    truth = np.concatenate((_figure(), hair))
    lean = .75 * Rotation.from_euler("x", 6, degrees=True).as_matrix()

    matrix, report = place_character(truth @ lean.T + (.01, .23, .02), source, _person(), _picture(truth))

    left = matrix[:3, :3] @ lean
    scale = np.cbrt(np.linalg.det(left))
    assert report["status"] == "placed" and abs(scale - 1.) < .015
    assert np.degrees(Rotation.from_matrix(left / scale).magnitude()) < 1.
    np.testing.assert_allclose(report["turned_deg"], (-6., 0., 0.), atol=1.)


def test_a_character_that_does_not_match_its_picture_is_not_turned():
    body = trimesh.util.concatenate(_parts())
    source = SimpleNamespace(posed_vertices=np.asarray(body.vertices), faces=np.asarray(body.faces), height=np.ptp(body.vertices[:, 1]))
    matrix, report = place_character(_figure() @ Rotation.from_euler("x", 6, degrees=True).as_matrix().T, source, _person(), np.full((SIZE, SIZE, 3), .95, np.float32))
    assert report["status"] == "kept" and np.array_equal(matrix, np.eye(4))


def test_a_character_already_on_its_picture_hardly_moves():
    truth = _figure()

    matrix, _ = place_by_picture(truth, _person(), _picture(truth))

    np.testing.assert_allclose(truth @ matrix[:3, :3].T + matrix[:3, 3], truth, atol=.012)


def test_a_picture_that_does_not_show_the_figure_is_not_used():
    truth = _figure()
    other = np.full((SIZE, SIZE, 3), .95, np.float32)
    other[200:260, 20:460] = .2
    for picture in (np.full((SIZE, SIZE, 3), .95, np.float32), other):
        matrix, report = place_by_picture(truth, _person(), picture)
        assert report["status"] == "kept"
        np.testing.assert_array_equal(matrix, np.eye(4))
