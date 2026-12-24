import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from mhr_binding import contact_ik
from mhr_binding.contact_ik import LEGS, _contacts, _knee_pole, _runs, _sole_lift, _two_bone


def test_two_bone_keeps_bone_lengths_and_bends_toward_pole():
    hip, knee, ankle = np.array([0., 1., 0.]), np.array([0., .55, .001]), np.array([0., .1, 0.])
    target = np.array([0., .2, .05])
    pole = np.array([0., 0., 1.])  # knee forward
    k2, a2 = _two_bone(hip, knee, ankle, target, pole)
    np.testing.assert_allclose(np.linalg.norm(k2 - hip), np.linalg.norm(knee - hip))
    np.testing.assert_allclose(np.linalg.norm(a2 - k2), np.linalg.norm(ankle - knee))
    np.testing.assert_allclose(a2, target, atol=1e-9)
    # the knee goes forward even though the input knee is almost straight; a backward pole flips it
    assert k2[2] > .05
    assert _two_bone(hip, knee, ankle, target, -pole)[0][2] < 0


@pytest.mark.parametrize("flex", [2., 15., 40.])
def test_knee_direction_is_found_from_almost_straight_legs(flex):
    joints = max(LEGS["left"].values(), key=lambda v: v if isinstance(v, int) else 0) + 2
    pos = np.zeros((4, joints, 3))
    hip, knee, ankle = (LEGS["left"][k] + 1 for k in ("hip", "knee", "ankle"))
    half = np.radians(flex) / 2
    pos[:, hip], pos[:, ankle] = [0., .4 * np.cos(half), 0.], [0., -.4 * np.cos(half), 0.]
    pos[:, knee] = [0., 0., .4 * np.sin(half)]
    rot = [Rotation.identity(4)] * joints
    np.testing.assert_allclose(_knee_pole(pos, rot, LEGS["left"]), [0., 0., 1.], atol=1e-9)


def test_a_slide_to_a_new_place_ends_the_stance():
    x = np.concatenate([np.zeros(20), np.linspace(0, .15, 9), np.full(20, .15)])  # 15 cm at 0.45 m/s, foot on the floor
    xz = np.stack([x, np.zeros(len(x))], 1)
    runs = _runs(_contacts(np.zeros(len(x)), xz, 0., 24.))
    assert len(runs) == 2
    for start, end in runs:
        assert np.ptp(x[start:end]) < .03


def test_slow_drift_stays_one_stance():
    x = np.linspace(0, .06, 49)  # 3 cm/s
    assert _runs(_contacts(np.zeros(49), np.stack([x, x], 1), 0., 24.)) == [(0, 49)]


def test_turning_the_foot_does_not_lift_its_sole():
    ankle = np.array([0., .10, 0.])
    sole = np.array([[0., .02, -.05], [0., .02, .15]])  # heel and toe joints, flat
    turn = Rotation.from_euler("x", -20, degrees=True)
    lift = _sole_lift(ankle, sole, turn, np.array([.02, .02]))
    turned = ankle + turn.apply(sole - ankle) - (0., lift, 0.)
    np.testing.assert_allclose(turned[:, 1].min(), .02, atol=1e-9)


def test_stances_fade_over_the_same_time_at_every_frame_rate():
    mask = np.zeros(60, bool)
    mask[20:40] = True
    slow, fast = contact_ik._blend_weights(mask, 24.0), contact_ik._blend_weights(np.repeat(mask, 2), 48.0)
    assert (slow > 0).sum() == 26 and (fast > 0).sum() == 52


def test_a_short_loss_of_contact_is_bridged_at_every_frame_rate():
    height = np.zeros(60)
    height[30:32] = 0.2
    still = np.zeros((60, 2))
    assert contact_ik._contacts(height, still, 0.0, 24.0).all()
    assert contact_ik._contacts(np.repeat(height, 2), np.repeat(still, 2, 0), 0.0, 48.0).all()
