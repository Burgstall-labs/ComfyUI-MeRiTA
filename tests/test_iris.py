"""The iris of the character: where the portrait shows it, and as large."""
import importlib

import numpy as np


def part(merita, name):
    return importlib.import_module(f"{merita.__name__}.moving_head.{name}")


def camera(points):
    k = 4000 / (1 - points[:, 2] / 2.0)
    return np.stack((points[:, 0] * k + 512, 512 - points[:, 1] * k), 1)


def test_the_ring_of_eye_points_gives_the_iris(merita):
    iris = part(merita, "iris")
    a = np.radians(np.arange(0, 360, 45))
    ring = np.stack((400 + 25 * np.cos(a), 300 + 25 * np.sin(a)), 1)
    ring[2] += [0, 1.0]  # one point a little off
    x, y, r = iris.ring(ring)
    assert np.allclose([x, y], [400, 300], atol=0.4) and abs(r - 25) < 0.4


def test_the_eyeball_turns_until_the_iris_is_where_the_portrait_shows_it(merita):
    iris = part(merita, "iris")
    eye, radius = np.array([0.031, 0.02, 0.05]), 0.0145
    front = np.array([0.0, 0.0, radius])
    seen = camera((eye + radius * np.array([[np.sin(0.12) * 0.8, -np.sin(0.12) * 0.6, np.cos(0.12)]])))[0]
    turn = iris.aim(eye, front, seen, camera)
    assert np.allclose(camera((eye + turn @ front)[None])[0], seen, atol=0.05)
    assert np.allclose(turn @ turn.T, np.eye(3), atol=1e-9)
    far = iris.aim(eye, front, seen + 400, camera, limit=15)
    assert abs(np.degrees(np.arccos((far @ front) @ front / radius**2)) - 15) < 0.01, "a wrong detection cannot turn the eye away"


def test_the_iris_has_the_size_of_the_portrait_within_human_limits(merita):
    iris = part(merita, "iris")
    eye = np.array([0.031, 0.02, 0.05])
    size = lambda mm: iris.radius([400, 300, mm / 1000 * 4000 / (1 - 0.05 / 2) / iris.RING], eye, camera, 1.0)
    assert abs(size(6.1) - 0.0061) < 2e-5
    assert size(9) == iris.LARGEST and size(2) == iris.SMALLEST


def test_a_lip_pushes_a_tooth_back_as_one_piece(merita):
    push = part(merita, "gumline").push_back
    a = np.radians(np.repeat(np.linspace(-70, 70, 29), 6))
    arch = np.stack((0.025 * np.sin(a), np.tile(np.linspace(0, 0.01, 6), 29), 0.025 * np.cos(a)), 1)
    need = np.zeros(len(arch))
    need[(np.abs(a - np.radians(30)) < 0.05) & (arch[:, 1] > 0.007)] = 0.003  # only the gum of one tooth is touched
    out = push(arch, need)
    assert (out >= need - 1e-9).all() and out.max() < 0.0032
    columns = out.reshape(29, 6)
    assert np.ptp(columns, axis=1).max() < 1e-9, "a tooth must not bend"
    assert np.abs(np.diff(columns[:, 0])).max() < 0.0007, "nor stand out from its neighbours"
    assert np.array_equal(push(arch, need * 0), need * 0)
