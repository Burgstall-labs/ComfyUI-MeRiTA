import numpy as np

from mhr_binding.contact_ik import _two_bone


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
