import numpy as np
import trimesh

from mhr_binding.refined_alignment import align_to_reference


def test_similarity_icp_recovers_scale_rotation_and_offset():
    reference = trimesh.creation.capsule(height=1.2, radius=.25, count=[24, 24])
    reference.vertices[:, 0] *= 1.6  # break rotational symmetry
    truth = np.eye(4)
    truth[:3, :3] = .47 * trimesh.transformations.rotation_matrix(np.radians(8), [0, 1, 0])[:3, :3]
    truth[:3, 3] = [.03, -.02, .01]
    refined = reference.copy()
    refined.apply_transform(np.linalg.inv(truth))
    matrix, cost = align_to_reference(reference, refined, samples=20_000)
    np.testing.assert_allclose(matrix, truth, atol=2e-3)
    assert cost < 1e-4  # surface sampling noise on a coarse capsule
