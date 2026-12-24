import importlib

import numpy as np
import pytest


def part(merita):
    return importlib.import_module(f"{merita.__name__}.moving_head.collar")


def neck_on_shirt(crease=True, n=50, step=2e-3):
    """a neck that stands on a shirt (or goes on straight): points, triangles, and for each triangle the place across and the height along the surface"""
    u = np.arange(n) * step - n * step / 2
    x, h = np.meshgrid(np.arange(n) * step, u)
    x, h = x.ravel(), h.ravel()
    up = h > 0
    points = np.where(up[:, None], np.c_[x, h, 0 * h], np.c_[x, 0 * h, -h] if crease else np.c_[x, h, 0 * h])
    k = np.arange(n * n).reshape(n, n)
    a, b, c, d = k[:-1, :-1].ravel(), k[:-1, 1:].ravel(), k[1:, 1:].ravel(), k[1:, :-1].ravel()
    faces = np.r_[np.c_[a, b, c], np.c_[a, c, d]]
    return points, faces, x[faces].mean(1), h[faces].mean(1)


def test_the_border_of_the_paint_goes_to_the_crease(merita):
    points, faces, x, h = neck_on_shirt()
    cloth = h < 0.004 + 0.003 * np.sin(x * 400)  # ragged and too high
    cloth |= np.hypot(x - 0.05, h - 0.012) < 0.003  # and a splash above it
    new = part(merita).sides(points, faces, cloth)
    assert (new == (h < 0)).all()


def test_without_a_crease_the_border_stays(merita):
    points, faces, x, h = neck_on_shirt(crease=False)
    cloth = h < 0.004
    assert (part(merita).sides(points, faces, cloth) == cloth).mean() > 0.98


def test_only_colours_that_can_be_told_apart_count(merita):
    rng = np.random.default_rng(0)
    skin = [0.75, 0.55, 0.45] + rng.normal(0, 0.03, (600, 3))
    shirt = [0.35, 0.15, 0.25] + rng.normal(0, 0.03, (600, 3))
    tell = part(merita).tell_apart(shirt, skin)
    assert tell(shirt).mean() > 0.98 and tell(skin).mean() < 0.02
    assert part(merita).tell_apart(skin[:300] + 0.01, skin[300:]) is None


def test_the_band_along_the_border_takes_the_colour_of_its_side(merita):
    points, faces, x, h = neck_on_shirt()
    middle = points[faces].mean(1)
    cloth, new = h < 0.005, h < 0
    colour = np.where(cloth[:, None], [0.4, 0.1, 0.2], [0.8, 0.6, 0.5])
    band, field, paint = part(merita).clean(points, faces, colour, cloth, new)
    assert band[cloth & ~new].all() and not band[np.abs(h) > 0.02].any()
    at = field[faces].mean(1)
    skin, garment = (h > 0.0025) & (h < 0.005), (h < -0.0025) & (h > -0.004)
    for k, c in ((skin, [0.8, 0.6, 0.5]), (garment, [0.4, 0.1, 0.2])):
        got, share = paint(middle[k], at[k])
        assert np.allclose(got, c, atol=0.02) and (share == 1).all()


def test_the_border_is_a_line_and_not_a_saw(merita):
    """the sides are known per triangle; the painted border must not follow every corner of them"""
    points, faces, x, h = neck_on_shirt(crease=False)
    new = h + 0.001 * np.sign(np.sin(x * 1571)) < 0  # teeth of 2 mm
    band, field, _ = part(merita).clean(points, faces, np.where(new[:, None], 0.2, 0.8) * np.ones(3), new, new)
    across, height = points[:, 0], points[:, 1]
    line = []
    for k in np.unique(across)[5:-5]:
        s = np.flatnonzero((across == k) & (np.abs(height) < 0.01))
        s = s[np.argsort(height[s])]
        line.append(np.interp(0, -field[s, 0], height[s]))
    assert np.std(line) < 0.0005


def test_a_shadow_far_from_the_garment_is_left_alone(merita):
    points, faces, x, h = neck_on_shirt(n=60)
    shadow = np.hypot(x - 0.06, h - 0.05) < 0.004  # as dark as the garment, 5 cm up the neck
    cloth = (h < 0.003) | shadow
    colour = np.where(cloth[:, None], [0.4, 0.1, 0.2], [0.8, 0.6, 0.5])
    band = part(merita).clean(points, faces, colour, cloth, part(merita).sides(points, faces, cloth))[0]
    assert band[(h > 0) & (h < 0.003)].all() and not band[shadow].any()


def test_the_border_does_not_jump_where_the_paint_is_far_from_the_crease(merita):
    """in front the paint of the skin runs over the whole band of the collar, at the sides it is right; the band is one piece all the same"""
    n = 90
    points, faces, x, h = neck_on_shirt(n=n)
    half = n * 2e-3 / 2
    cloth = h < np.where(np.abs(x - half) < 0.045, -0.0155, 0.001)
    new = part(merita).sides(points, faces, cloth)
    assert (new == (h < 0)).mean() > 0.995


def test_a_soft_crease_in_the_middle_is_enough(merita):
    """where the crease is rounded off, the border goes on from one side to the other"""
    n = 90
    points, faces, x, h = neck_on_shirt(n=n)
    half = n * 2e-3 / 2
    soft = np.exp(-(((points[:, 0] - half) / 0.02) ** 2))
    low = points[:, 1] < 0.008
    points[low, 1] += 0.004 * soft[low] * np.exp(-points[low, 2] / 0.004)
    cloth = h < np.where(np.abs(x - half) < 0.045, -0.0155, 0.001)
    new = part(merita).sides(points, faces, cloth)
    assert new[h < -0.006].all() and not new[h > 0.008].any()


@pytest.mark.parametrize("turned", [False, True])
def test_a_border_on_the_inside_does_not_show_on_the_outside(merita, turned):
    """under the shirt the skin goes on, 3 mm behind the cloth: the border there is not painted onto the shirt"""
    points, faces, x, h = neck_on_shirt(crease=False)
    n = len(points)
    both, all_ = np.r_[points, points - [0, 0, 0.003]], np.r_[faces, (faces[:, ::-1] if turned else faces) + n]
    cloth = np.r_[np.ones(len(faces), bool), h < 0]  # the shirt covers everything outside; inside is a border in the middle
    colour = np.where(cloth[:, None], [0.4, 0.05, 0.13], [0.6, 0.35, 0.3])
    colour[len(faces) :][(h < 0) & (h > -0.012)] = [0.5, 0.2, 0.2]  # inside the paint is mixed
    band, value, paint = part(merita).clean(both, all_, colour, cloth, cloth)
    assert not band[: len(faces)].any() and band[len(faces) :].any()
    share = paint(both[all_].mean(1), value[all_].mean(1))[1]
    assert (share[: len(faces)] == 0).all() and share[len(faces) :].max() == 1


def test_a_loose_piece_keeps_its_paint(merita):
    """a crumb of cloth without a connection to the rest: nothing says that it is something else"""
    points, faces, x, h = neck_on_shirt()
    n = len(points)
    crumb = np.array([[0, 0, 0], [2, 0, 0], [0, 2, 0], [2, 2, 0]]) * 1e-3 + [0.05, 0.02, 0.02]
    points, faces = np.r_[points, crumb], np.r_[faces, [[n, n + 1, n + 2], [n + 1, n + 3, n + 2]]]
    cloth = np.r_[h < 0.004, [True, False]]
    assert (part(merita).sides(points, faces, cloth)[-2:] == [True, False]).all()
