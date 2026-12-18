"""Synthetic two-arm MHR-like rig used by the binding tests."""
import io

import numpy as np
from PIL import Image
import trimesh

from mhr_binding.export import _write_glb

# MHR skin indices: elbow, wrist and one finger per side.
ARMS = {-1.: (40, 42, 43), 1.: (76, 78, 79)}
NECK = 111


class _Writer:
    def __init__(self):
        self.binary, self.views, self.accessors = bytearray(), [], []

    def add(self, array, component, kind, target=None):
        array = np.ascontiguousarray(array)
        self.binary.extend(b"\0" * (-len(self.binary) % 4))
        view = {"buffer": 0, "byteOffset": len(self.binary), "byteLength": array.nbytes}
        if target:
            view["target"] = target
        self.views.append(view)
        self.binary.extend(array.tobytes())
        accessor = {"bufferView": len(self.views) - 1, "componentType": component, "count": len(array), "type": kind}
        if kind == "VEC3" and component == 5126:
            accessor.update(min=array.min(0).tolist(), max=array.max(0).tolist())
        self.accessors.append(accessor)
        return len(self.accessors) - 1


def _arm(radius, finger_sleeve=False, shift=0.):
    """Both forearms and hands as open tubes along x, in bind space.

    ``finger_sleeve`` skins the last 2 cm of sleeve to the finger, as weight
    transfer does next to a fused reconstructed hand. ``shift`` lengthens the
    forearm, moving the hand away from the skeleton's wrist."""
    vertices, faces, joints = [], [], []
    for side, (elbow, wrist, finger) in ARMS.items():
        xs = np.arange(.25, .75001 + shift, .005)
        offset = len(vertices)
        for x in xs:
            skinned = x - shift * (x > .5)
            for k in range(24):
                angle = 2 * np.pi * k / 24
                vertices.append([side * x, 1. + radius * np.cos(angle), radius * np.sin(angle)])
                joints.append(finger if finger_sleeve and .53 <= skinned < .55 else elbow if skinned < .55 else wrist if skinned < .63 else finger)
        for i in range(len(xs) - 1):
            for k in range(24):
                a, b = offset + i * 24 + k, offset + i * 24 + (k + 1) % 24
                c, d = a + 24, b + 24
                faces += [[a, b, c], [b, d, c]] if side > 0 else [[a, c, b], [b, c, d]]
    return np.asarray(vertices, "<f4"), np.asarray(faces, "<u4"), np.asarray(joints)


def _skeleton_nodes():
    nodes = [{"name": f"bone_{j:03d}"} for j in range(127)]
    roots = set(range(127))
    for side, (elbow, wrist, finger) in ARMS.items():
        nodes[elbow]["translation"] = [side * .3, 1., 0.]
        nodes[wrist]["translation"] = [side * .25, 0., 0.]
        nodes[finger]["translation"] = [side * .08, 0., 0.]
        nodes[elbow]["children"] = [wrist]
        nodes[wrist]["children"] = [finger]
        roots -= {wrist, finger}
    world = np.zeros((127, 3))
    for side, (elbow, wrist, finger) in ARMS.items():
        world[elbow] = [side * .3, 1., 0.]
        world[wrist] = [side * .55, 1., 0.]
        world[finger] = [side * .63, 1., 0.]
    return nodes, sorted(roots), world


def _neck(offset):
    """A short skin-textured tube skinned to the neck."""
    angle = 2 * np.pi * np.arange(24) / 24
    vertices = [[x, 1.4 + .05 * np.cos(angle[k]), .05 * np.sin(angle[k])] for x in (-.03, -.01, .01, .03) for k in range(24)]
    faces = [[offset + r + k, offset + r + 24 + k, offset + r + (k + 1) % 24] for r in (0, 24, 48) for k in range(24)] + \
            [[offset + r + (k + 1) % 24, offset + r + 24 + k, offset + r + 24 + (k + 1) % 24] for r in (0, 24, 48) for k in range(24)]
    return np.asarray(vertices, "<f4"), np.asarray(faces, "<u4"), np.full(96, NECK)


def _write(path, radius, *, textured, animated=False, finger_sleeve=False, shift=0.):
    writer = _Writer()
    vertices, faces, dominant = _arm(radius, finger_sleeve, shift)
    arm_count = len(vertices)
    if textured:
        neck = _neck(arm_count)
        vertices, faces, dominant = (np.concatenate((a, b)) for a, b in zip((vertices, faces, dominant), neck))
    joints = np.zeros((len(vertices), 4), "u1"); joints[:, 0] = dominant
    weights = np.zeros((len(vertices), 4), "<f4"); weights[:, 0] = 1
    nodes, roots, world = _skeleton_nodes()
    ibm = np.tile(np.eye(4), (127, 1, 1)); ibm[:, :3, 3] = -world
    normals = trimesh.Trimesh(vertices, faces.reshape(-1, 3), process=False).vertex_normals.astype("<f4")
    attributes = {"POSITION": writer.add(vertices, 5126, "VEC3", 34962),
                  "NORMAL": writer.add(normals, 5126, "VEC3", 34962),
                  "JOINTS_0": writer.add(joints, 5121, "VEC4", 34962),
                  "WEIGHTS_0": writer.add(weights, 5126, "VEC4", 34962)}
    document = {"asset": {"version": "2.0"}, "scene": 0, "materials": [{"doubleSided": True}]}
    if textured:
        # Sleeve (red) before the wrist, darker hand skin beyond it, neck skin.
        uv = np.where(np.abs(vertices[:, :1]) < .55, 1 / 6, .5).repeat(2, 1).astype("<f4")
        uv[arm_count:] = 5 / 6
        attributes["TEXCOORD_0"] = writer.add(uv, 5126, "VEC2", 34962)
        png = io.BytesIO(); Image.fromarray(np.array([[[200, 30, 30], [120, 70, 50], [180, 130, 100]]], np.uint8)).save(png, "PNG")
        image = writer.add(np.frombuffer(png.getvalue(), np.uint8), 5121, "SCALAR")
        document["images"] = [{"bufferView": writer.accessors[image]["bufferView"], "mimeType": "image/png"}]
        document["textures"] = [{"source": 0, "sampler": 0}]
        document["samplers"] = [{"magFilter": 9728, "minFilter": 9728}]
        document["materials"][0]["pbrMetallicRoughness"] = {"baseColorTexture": {"index": 0}}
    mesh_node = len(nodes)
    nodes.append({"name": "mesh", "mesh": 0, "skin": 0})
    document.update(nodes=nodes, scenes=[{"nodes": roots + [mesh_node]}],
                    meshes=[{"primitives": [{"attributes": attributes, "material": 0,
                                             "indices": writer.add(faces.reshape(-1), 5125, "SCALAR", 34963)}]}],
                    skins=[{"joints": list(range(127)),
                            "inverseBindMatrices": writer.add(ibm.transpose(0, 2, 1).reshape(-1, 16).astype("<f4"), 5126, "MAT4")}])
    if animated:
        times = writer.add(np.array([0., 1.], "<f4"), 5126, "SCALAR")
        bend = writer.add(np.array([[0, 0, 0, 1], [0, 0, np.sin(.4), np.cos(.4)]], "<f4"), 5126, "VEC4")
        document["animations"] = [{"samplers": [{"input": times, "output": bend}],
                                   "channels": [{"sampler": 0, "target": {"node": 42, "path": "rotation"}},
                                                {"sampler": 0, "target": {"node": 43, "path": "rotation"}}]}]
    document.update(buffers=[{"byteLength": len(writer.binary)}], bufferViews=writer.views, accessors=writer.accessors)
    _write_glb(path, document, bytes(writer.binary))
