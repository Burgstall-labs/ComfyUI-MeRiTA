"""Long hair keeps together between head and back."""
import importlib

import numpy as np


def part(merita):
    return importlib.import_module(f"{merita.__name__}.mhr_binding.hanging_hair")


def curtain(distance, step=0.004):
    """a sheet of hair behind the neck, 50 cm high; its upper half follows the head (joint 1), its lower half the back (joint 0)"""
    x, y = np.meshgrid(np.arange(-0.08, 0.08, step), np.arange(1.2, 1.7, step))
    n = np.arange(x.size).reshape(x.shape)
    edges = np.concatenate([np.stack((a.ravel(), b.ravel()), 1) for a, b in ((n[:, :-1], n[:, 1:]), (n[:-1], n[1:]))])
    points = np.stack((x.ravel(), y.ravel(), np.full(x.size, -distance)), 1)
    up = points[:, 1] > 1.5
    return points, edges, np.stack((~up, up), 1).astype(float)


LOW, HIGH, HEAD = np.array([0, 1.44, 0.0]), np.array([0, 1.54, 0.0]), np.array([False, True])


def test_the_change_from_head_to_back_is_as_wide_as_the_hair_is_far_from_the_neck(merita):
    points, edges, weights = curtain(0.15)
    new, changed = part(merita).spread(weights, points, edges, HEAD, LOW, HIGH)
    assert np.allclose(new.sum(1), 1)
    jump = np.abs(new[edges[:, 0], 1] - new[edges[:, 1], 1]) / 0.004 * 0.15
    assert jump.max() < 1.6
    y = points[:, 1]
    assert np.allclose(new[y > 1.62], weights[y > 1.62])  # the top of the head stays with the head
    assert np.allclose(new[y < 1.27], weights[y < 1.27])
    middle = new[np.abs(y - 1.42) < 0.01, 1]
    assert np.all((middle > 0.2) & (middle < 0.8))


def test_a_collar_next_to_the_neck_is_left_alone(merita):
    points, edges, weights = curtain(0.07)
    new, changed = part(merita).spread(weights, points, edges, HEAD, LOW, HIGH)
    assert not changed.any() and new is weights


def sheet():
    points = curtain(0.15)[0]
    columns, rows = 40, len(points) // 40
    n = np.arange(columns * rows).reshape(rows, columns)
    a, b, c, d = n[:-1, :-1].ravel(), n[:-1, 1:].ravel(), n[1:, 1:].ravel(), n[1:, :-1].ravel()
    return points, np.concatenate((np.stack((a, b, c), 1), np.stack((a, c, d), 1)))


def test_normals_left_over_from_a_fold_are_taken_from_the_surface(merita):
    points, faces = sheet()
    normals = np.tile([0.0, 0.0, 1.0], (len(points), 1))
    fold = np.abs(points[:, 1] - 1.5) < 0.006
    old = normals.copy()
    old[fold] = [0.0, 1.0, 0.0]
    old[0] = [0.2, 0.0, 0.98]  # a little shading is no mistake
    new = part(merita).follow_surface(points, old, faces, np.arange(len(points)))
    assert fold.sum() > 10 and np.allclose(new[fold], normals[fold])
    assert np.allclose(new[~fold], old[~fold])


def test_two_sheets_that_lie_on_each_other_keep_their_normals(merita):
    points, faces = sheet()
    n = len(points)
    normals = np.tile([0.0, 0.0, 1.0], (n, 1))
    both = np.concatenate((points, points)), np.concatenate((normals, -normals)), np.concatenate((faces, faces[:, ::-1] + n))
    new = part(merita).follow_surface(both[0], both[1], both[2], np.tile(np.arange(n), 2))
    assert np.allclose(new, both[1])
