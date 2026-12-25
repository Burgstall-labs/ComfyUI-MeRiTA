import numpy as np
import pytest
import trimesh

from mhr_binding.hand_touch import FAR_MM, FLIP, hand_touch


def _scene():
    """A ball as the body of the estimator and a small one of an arm right at the hands."""
    parents = np.zeros(127, int)
    parents[0] = -1
    for shoulder in (39, 75):
        parents[shoulder + 1:shoulder + 5] = np.arange(shoulder, shoulder + 4)
    body, arm = trimesh.creation.icosphere(4, .2), trimesh.creation.icosphere(2, .005)
    arm.apply_translation((.215, 0, 0))
    vertices = np.r_[body.vertices, arm.vertices]
    faces = np.r_[body.faces, arm.faces + len(body.vertices)]
    joints = np.repeat((0, 40), (len(body.vertices), len(arm.vertices)))[:, None]
    return parents, vertices, faces, joints, np.ones_like(joints, float)


def _person(vertices, distance):
    places = np.full((127, 3), 1.)
    places[[42, 43]] = (.2 + distance, 0, 0)
    return [{"pred_vertices": vertices * FLIP, "pred_joint_coords": places * FLIP}]


@pytest.mark.parametrize("turned", (False, True))
def test_the_distance_of_every_hand_joint_to_the_body_without_arms(turned):
    parents, vertices, faces, joints, weights = _scene()
    pose = {"frames": [_person(vertices, d) for d in (.01, .01, -.01, .4)]}
    note = hand_touch(pose, faces[:, ::-1] if turned else faces, joints, weights, parents, first_motion_frame=1)
    assert note["left"]["joints"] == [42, 43] and note["right"]["joints"] == [78, 79]
    mm = np.array(note["left"]["mm"])
    assert (mm[0] == FAR_MM).all()  # still on the way from the rest pose
    assert np.abs(mm[1:3, :] - [[10], [-10]]).max() <= 1  # the arm next to the hand is not the body
    assert (mm[3] == FAR_MM).all()


def test_another_surface_gives_no_note():
    parents, vertices, faces, joints, weights = _scene()
    assert hand_touch({"frames": [_person(vertices[:-1], .01)]}, faces, joints, weights, parents) is None
