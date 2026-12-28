"""Stand the animated character on y = 0 (CPU, numpy and scipy).

The MHR skeleton holds its pelvis at the height of its standard body in the rest pose. With the shorter legs of an estimated
person the soles end centimetres above zero, and a viewer with a ground plane there shows the character floating.
The whole skeleton is moved by one amount through the node above it, in its fixed place and in its animated one: the motion itself
stays as it is.
"""
import struct

import numpy as np

from .arm_clearance import _world
from .arm_weight_blend import _subtree
from .contact_ik import LEGS, _tracks
from .export import _write_glb
from .glb import read_accessor, read_glb_bytes
from .neck_weight_blend import _rows

PLANTED = 5  # percentile over the frames of the lowest foot vertex: where the planted foot is, whatever lifts and jumps


def stand_on_floor(source, output):
    """Write ``source`` to ``output`` with its soles on y = 0; returns the report."""
    data = bytearray(source.read_bytes())
    document, binary = read_glb_bytes(bytes(data))
    mesh_node = next(node for node in document["nodes"] if "mesh" in node and "skin" in node)
    attributes = document["meshes"][mesh_node["mesh"]]["primitives"][0]["attributes"]
    vertices = read_accessor(document, binary, attributes["POSITION"]).astype(np.float64)
    joints, weights = _rows(document, binary, attributes)
    joints, weights = joints.astype(np.int64), weights.astype(np.float64)
    skin = document["skins"][mesh_node["skin"]]
    slot = {n: j for j, n in enumerate(skin["joints"])}
    above = {c: i for i, n in enumerate(document["nodes"]) for c in n.get("children", [])}
    parents = [slot.get(above.get(n), -1) for n in skin["joints"]]
    feet = set().union(*(_subtree(parents, leg["ankle"]) for leg in LEGS.values() if leg["ankle"] < len(parents)))
    foot = np.flatnonzero((weights * np.isin(joints, list(feet))).sum(1) >= .5)
    top = skin["joints"][0]
    while top in above:
        top = above[top]
    if not len(foot) or top in slot or "matrix" in document["nodes"][top]:
        data_out, report = bytes(data), {"status": "skipped", "reason": "no feet, or no node above the skeleton"}
        output.write_bytes(data_out)
        return report
    n_json = struct.unpack("<I", data[12:16])[0]
    times, local_t, local_r, parent, channels = _tracks(data, document, 20 + n_json + 8)
    rot, pos = _world(local_t, local_r, parent, np.array([n.get("scale", [1, 1, 1]) for n in document["nodes"]], float))
    nodes = np.array(skin["joints"])
    world = np.concatenate([rot[:, nodes], pos[:, nodes, :, None]], 3)[:, :, 1]  # only the row that gives the height
    ibm = read_accessor(document, binary, skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1).astype(np.float64)
    joints, weights, points = joints[foot], weights[foot], np.c_[vertices[foot], np.ones(len(foot))]
    bound = np.zeros((len(foot), len(nodes), 4))  # every vertex in the frames of the joints it follows, times their weight
    for k in range(joints.shape[1]):
        np.add.at(bound, (np.arange(len(foot)), joints[:, k]), weights[:, k, None] * np.einsum("nij,nj->ni", ibm[joints[:, k]], points))
    used = np.flatnonzero(np.abs(bound).sum((0, 2)) > 0)
    lowest = np.array([np.einsum("njk,jk->n", bound[:, used], frame[used]).min() for frame in world])
    drop = float(np.percentile(lowest, PLANTED))
    node = document["nodes"][top]
    x, y, z = node.get("translation", (0., 0., 0.))
    node["translation"] = [x, y - drop, z]
    if (top, "translation") in channels:  # an animated place overrides the fixed one
        start, count, width = channels[top, "translation"]
        start -= 20 + n_json + 8
        place = np.frombuffer(binary, np.float32, count * width, start).reshape(count, width).copy()
        place[:, 1] -= drop
        binary = binary[:start] + place.tobytes() + binary[start + place.nbytes:]
        samplers = document["animations"][0]["samplers"]
        track = next(c["sampler"] for c in document["animations"][0]["channels"] if c["target"] == {"node": top, "path": "translation"})
        document["accessors"][samplers[track]["output"]].update(min=place.min(0).tolist(), max=place.max(0).tolist())
    _write_glb(output, document, binary)
    return {"status": "accepted", "lowered_m": round(drop, 4)}
