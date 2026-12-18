import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from mhr_binding.contact_ik import LEGS, _knee_pole, _two_bone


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
