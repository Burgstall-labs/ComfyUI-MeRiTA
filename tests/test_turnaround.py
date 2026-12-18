import numpy as np
import pytest
import torch


def sheet(height=960, figure=860, top=60, background=255, count=4, width=2400, arms=200):
    rgb = np.full((height, width, 3), background, np.uint8)
    for i in range(count):
        cx = int(width * (i + .5) / count)
        rgb[top:top + figure, cx - 45:cx + 45] = (90, 60 + 20 * i, 40)
        for s in range(arms):  # 50-degree arms
            y = top + int(.2 * figure) + int(s * .84)
            rgb[y:y + 14, cx + 40 + s:cx + 46 + s] = rgb[y:y + 14, cx - 46 - s:cx - 40 - s] = (200, 150, 120)
    return rgb


@pytest.fixture
def turnaround(merita):
    return merita.generate_nodes.frame_views, merita.generate_nodes.split_sheet


def framed(turnaround, rgb, canvas=1024, margin=104):
    frame, split = turnaround
    views = [torch.from_numpy(v.astype(np.float32) / 255)[None] for v in split(rgb)]
    return frame(views, [(v.min(-1).values < .9).float() for v in views], canvas, margin)


def test_views_keep_order_and_native_pixels(turnaround):
    rgb = sheet()
    views = turnaround[1](rgb)
    assert [v.shape for v in views] == [(960, 960, 3)] * 4
    assert [int(v[500, 480, 1]) for v in views] == [60, 80, 100, 120]


@pytest.mark.parametrize("change, message", [({"count": 3}, "Found 3"), ({"count": 5, "width": 3000}, "Found 5"), ({"figure": 150}, "too short")])
def test_broken_sheets_are_explained(turnaround, change, message):
    with pytest.raises(ValueError, match=message):
        turnaround[1](sheet(**change))


def test_scene_background_is_rejected(turnaround):
    rgb = sheet()
    rgb[:, :1200] = np.random.default_rng(0).integers(0, 255, (960, 1200, 3), np.uint8)
    with pytest.raises(ValueError, match="plain, uniform background"):
        turnaround[1](rgb)


def test_framing_pastes_native_pixels_at_the_margin(turnaround):
    views, report = framed(turnaround, sheet())
    rows = torch.nonzero(views[0][0].sum(-1).any(1))
    assert report["scale"] == 1 and report["offset_xy"] == [32, 44] and int(rows[0]) == 104
    assert report["open_armpits"]


@pytest.mark.parametrize("height, figure, top", [(1536, 1400, 70), (960, 700, 200), (1024, 860, 20)])
def test_other_sheet_sizes_fit_the_canvas(turnaround, height, figure, top):
    views, report = framed(turnaround, sheet(height=height, figure=figure, top=top, width=height * 5 // 2))
    rows = torch.nonzero(views[0][0].sum(-1).any(1))
    assert abs(int(rows[0]) - 104) <= 1 and int(rows[-1]) < 1023
    assert (report["scale"] == 1) == (figure <= 920)


def test_arms_at_the_sides_warn_but_run(turnaround, caplog):
    _, report = framed(turnaround, sheet(arms=0))
    assert not report["open_armpits"] and "armpits" in caplog.text


@pytest.mark.parametrize("background", [237, 245, 255])
def test_noise_on_an_off_white_background_is_not_a_figure(turnaround, background):
    noise = np.random.default_rng(0).normal(0, 2, (960, 2400, 3))
    views = turnaround[1](np.clip(sheet(background=background) + noise, 0, 255).astype(np.uint8))
    assert [abs(int(v[500, 480, 1]) - g) < 12 for v, g in zip(views, (60, 80, 100, 120))] == [True] * 4
