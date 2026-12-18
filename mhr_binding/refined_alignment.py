"""Similarity alignment of a refined mesh back onto the coarse mesh it was refined from."""
import numpy as np
import trimesh


def align_to_reference(reference, refined, samples=200_000, seed=0):
    """Similarity ICP of the refined surface onto the reference surface, started from matched centroid/RMS radius."""
    rng = np.random.default_rng(seed)
    target = trimesh.sample.sample_surface(reference, samples, seed=rng)[0]
    source = trimesh.sample.sample_surface(refined, samples, seed=rng)[0]
    tc, sc = target.mean(0), source.mean(0)
    scale = np.sqrt(((target - tc) ** 2).sum(1).mean() / ((source - sc) ** 2).sum(1).mean())
    init = np.eye(4)
    init[:3, :3] *= scale
    init[:3, 3] = tc - sc * scale
    matrix, _, cost = trimesh.registration.icp(source, target, initial=init, max_iterations=60,
                                               threshold=1e-7, reflection=False, scale=True)
    return matrix, float(cost)
