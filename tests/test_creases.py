import importlib

import numpy as np


def part(merita):
    return importlib.import_module(f"{merita.__name__}.moving_head.creases")


def sheet(n=24, step=2.5e-3):
    x, y = np.meshgrid(np.arange(n) * step, np.arange(n) * step)
    points = np.stack((x.ravel(), y.ravel(), 0.002 * np.sin(x.ravel() * 60)), 1)
    k = np.arange(n * n).reshape(n, n)
    a, b, c, d = k[:-1, :-1].ravel(), k[:-1, 1:].ravel(), k[1:, 1:].ravel(), k[1:, :-1].ravel()
    return points, np.r_[np.c_[a, b, c], np.c_[a, c, d]]


def test_a_smooth_surface_stays_as_it_is(merita):
    points, faces = sheet()
    out, moved = part(merita).smooth_out(points, faces)
    assert not moved.any() and (out == points).all()


def test_a_folded_spot_is_spread_out_again(merita):
    points, faces = sheet()
    bad = points.copy()
    bad[12 * 24 + 12] += [4e-3, 3e-3, 1e-3]  # over its neighbours: triangles turn inside out
    creases = part(merita)
    assert creases.flipped(bad, faces).any()
    out, moved = creases.smooth_out(bad, faces)
    assert not creases.flipped(out, faces).any()
    assert np.linalg.norm(out - points, axis=1).max() < 1.5e-3
    far = np.linalg.norm(points - points[12 * 24 + 12], axis=1) > 0.012
    assert (out[far] == bad[far]).all()


def test_the_edge_of_a_hem_is_no_crease(merita):
    """cloth 4 mm thick that turns round at its edge"""
    n = 24
    u = np.arange(3 * n) * 2e-3
    long = 0.05
    line = np.where(u[:, None] < long, np.c_[u, 0 * u], 0)
    turn = (u >= long) & (u < long + 0.0063)
    a = (u[turn] - long) / 0.002
    line[turn] = np.c_[long + 0.002 * np.sin(a), 0.002 - 0.002 * np.cos(a)]
    back = u >= long + 0.0063
    line[back] = np.c_[long - (u[back] - long - 0.0063), 0 * u[back] + 0.004]
    points = np.concatenate([np.c_[line[:, 0], np.full(len(u), k * 2e-3), line[:, 1]] for k in range(n)])
    k = np.arange(len(points)).reshape(n, -1)
    a, b, c, d = k[:-1, :-1].ravel(), k[:-1, 1:].ravel(), k[1:, 1:].ravel(), k[1:, :-1].ravel()
    faces = np.r_[np.c_[a, b, c], np.c_[a, c, d]]
    assert not part(merita).flipped(points, faces).any()


def test_points_on_a_texture_seam_stay_together(merita):
    points, faces = sheet()
    points[12 * 24 + 12] += [4e-3, 3e-3, 1e-3]
    left = faces[:, 0] % 24 < 12
    twice = np.r_[points, points]
    cut = np.r_[faces[left], faces[~left] + len(points)]
    out, moved = part(merita).smooth_out(twice, cut)
    used = np.intersect1d(np.unique(faces[left]), np.unique(faces[~left]))
    assert moved.any() and np.allclose(out[used], out[used + len(points)], atol=1e-9)


def test_a_dent_goes_only_where_it_is_asked_for(merita):
    """next to the new face even a triangle that only leans shows as a dent; elsewhere it may be a fold of the cloth"""
    points, faces = sheet()
    bad = points.copy()
    bad[12 * 24 + 12, 2] += 3e-3
    creases = part(merita)
    assert not creases.smooth_out(bad, faces)[1].any()
    out, moved = creases.smooth_out(bad, faces, np.linalg.norm(points - points[12 * 24 + 12], axis=1) < 0.01)
    assert moved.any() and np.abs(out - points).max() < 1.2e-3
    out, moved = creases.smooth_out(bad, faces, points[:, 0] < 0.01)
    assert not moved.any()


def test_where_two_walls_cancel_out_the_old_normal_stays(merita):
    points, faces = sheet()
    both = np.r_[faces[:1], faces[:1, ::-1]]
    old = np.tile([0, 0, 1.0], (len(points), 1))
    n = part(merita).normals(points, both, old)
    assert np.allclose(np.linalg.norm(n, axis=1), 1) and (n[faces[0]] == old[0]).all()


def test_a_lining_lies_behind_the_surface_with_whole_normals(merita):
    """triangles without area, and slivers next to nothing, have no direction of their own"""
    points, faces = sheet()
    n = len(points)
    points = np.r_[points, [[0.2, 0, 0], [0.201, 0, 0], [0.202, 0, 0], [0.3, 0, 0], [0.301, 0, 0], [0.3, 2e-9, 0]]]
    faces = np.r_[faces, [[n, n + 1, n + 2], [n + 3, n + 4, n + 5]]]
    old = np.tile([0, 0, 1.0], (len(points), 1))
    where, normal, source = part(merita).lining(points, faces, old, 0.0003)
    assert len(where) == len(normal) == len(source) == 3 * (len(faces) - 1)
    assert np.allclose(np.linalg.norm(normal, axis=1), 1, atol=1e-6)
    assert np.allclose(np.linalg.norm(where - points[source], axis=1), 0.0003, atol=1e-8)
    assert ((where - points[source])[:, 2] < 0).all() and (normal[:, 2] < 0).all()
    a, b, c = where[:3]
    assert np.cross(b - a, c - a)[2] < 0


def test_lumpy_skin_becomes_even(merita):
    points, faces = sheet(41, 1.2e-3)
    middle = points[20 * 41 + 20]
    far = np.linalg.norm(points - middle, axis=1)
    lumps = points.copy()
    lumps[:, 2] += 0.0015 * np.sin(points[:, 0] * 1500) * np.sin(points[:, 1] * 1300) * (far < 0.010)
    out, moved = part(merita).even_out(lumps, faces, far < 0.018)
    before, after = (np.abs(p[:, 2] - points[:, 2])[far < 0.010] for p in (lumps, out))
    assert before.max() > 1.2e-3 and after.max() < 0.4e-3 and after.mean() < 0.25 * before.mean()
    assert (out[far >= 0.018] == lumps[far >= 0.018]).all() and not moved[far >= 0.018].any()


def test_even_skin_is_left_alone(merita):
    """also where it is curved like a cheek and cut into triangles of uneven size"""
    points, faces = sheet(41, 1.2e-3)
    points[:, :2] += np.random.default_rng(0).uniform(-3e-4, 3e-4, (len(points), 2))
    points[:, 2] = 0.07 - np.sqrt(0.07**2 - ((points[:, :2] - points[:, :2].mean(0)) ** 2).sum(1))
    out, moved = part(merita).even_out(points, faces, np.ones(len(points), bool))
    assert not moved.any() and (out == points).all()


def test_even_skin_keeps_a_texture_seam_closed(merita):
    points, faces = sheet(41, 1.2e-3)
    points[:, 2] += 0.0015 * np.sin(points[:, 0] * 1500) * np.sin(points[:, 1] * 1300)
    left = faces[:, 0] % 41 < 20
    out, moved = part(merita).even_out(np.r_[points, points], np.r_[faces[left], faces[~left] + len(points)], np.ones(2 * len(points), bool))
    used = np.intersect1d(np.unique(faces[left]), np.unique(faces[~left]))
    assert moved.any() and np.allclose(out[used], out[used + len(points)], atol=1e-9)


def test_the_covered_edge_of_lumpy_skin_stays_where_it_is(merita):
    """Under the chin the skin of the neck ends below the new face and moves with it. Drawn back by 4 mm it came out there when the mouth opened"""
    creases = part(merita)
    points, faces = sheet()
    even = points[:, 2].copy()
    points[:, 2] += 0.0008 * np.random.default_rng(0).standard_normal(len(points))
    left = points[:, 0] == points[:, 0].min()

    out, moved = creases.even_out(points, faces, np.ones(len(points), bool), left)

    assert np.array_equal(out[left], points[left]) and not moved[left].any()
    assert np.abs(out[:, 2] - even)[~left].mean() < 0.6 * np.abs(points[:, 2] - even)[~left].mean()


def test_the_rim_of_a_small_hole_goes_with_the_skin_around_it(merita):
    """left behind, it would be a pit"""
    creases = part(merita)
    points, faces = sheet()
    middle = 12 * 24 + 12
    around = np.linalg.norm(points - points[middle], axis=1)
    points[:, 2] += 0.003 * np.exp(-((around / 0.004) ** 2))
    faces = np.delete(faces, np.flatnonzero((faces == middle).any(1))[0], axis=0)

    out, moved = creases.even_out(points, faces, np.ones(len(points), bool), points[:, 0] == points[:, 0].min())

    assert moved[middle] and out[middle, 2] < points[middle, 2] - 0.001


def test_only_the_edge_is_held(merita):
    """skin inside the surface is evened out also where something lies over it"""
    creases = part(merita)
    points, faces = sheet()
    points[:, 2] += 0.0008 * np.random.default_rng(0).standard_normal(len(points))
    everywhere = np.ones(len(points), bool)

    out, moved = creases.even_out(points, faces, everywhere, everywhere)

    assert moved[12 * 24 + 5 : 12 * 24 + 19].mean() > 0.8


def test_evening_out_turns_no_triangle_over(merita):
    """thin triangles, as the generated surface has them, turned over where one corner went further than the others"""
    creases = part(merita)
    points, faces = sheet(41, 1.2e-3)
    rng = np.random.default_rng(2)
    points[:, :2] += rng.uniform(-5.8e-4, 5.8e-4, (len(points), 2))
    points[:, 2] += 0.0012 * np.sin(points[:, 0] * 900) * np.sin(points[:, 1] * 700)
    points, _ = creases.smooth_out(points, faces)
    assert not creases.flipped(points, faces).any()

    out, moved = creases.even_out(points, faces, points[:, 0] > 0.02)

    assert moved.any() and not creases.flipped(out, faces).any()
