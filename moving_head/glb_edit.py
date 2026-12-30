"""Read a GLB, append accessors and pictures to it, write it back."""

import io
import json
import struct

import numpy as np
from PIL import Image

COMPONENTS = {5120: "i1", 5121: "u1", 5122: "<i2", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
SIZES = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def load(p):
    """GLB file -> (document, binary)"""
    with open(p, "rb") as f:
        b = f.read()
        n = struct.unpack("<I", b[12:16])[0]
        return json.loads(b[20 : 20 + n]), bytearray(b[28 + n : 28 + n + struct.unpack("<I", b[20 + n : 24 + n])[0]])


def accessor(d, b, i):
    a = d["accessors"][i]
    k = SIZES[a["type"]]
    if "bufferView" in a:
        v = d["bufferViews"][a["bufferView"]]
        o = v.get("byteOffset", 0) + a.get("byteOffset", 0)
        assert "byteStride" not in v or v["byteStride"] == k * np.dtype(COMPONENTS[a["componentType"]]).itemsize
        x = np.frombuffer(b, COMPONENTS[a["componentType"]], a["count"] * k, o).reshape(-1, k).copy()
    else:
        x = np.zeros((a["count"], k), COMPONENTS[a["componentType"]])
    if s := a.get("sparse"):  # only the listed ones differ
        part = lambda q, t, n: np.frombuffer(b, COMPONENTS[t], s["count"] * n, d["bufferViews"][q["bufferView"]].get("byteOffset", 0) + q.get("byteOffset", 0))
        x[part(s["indices"], s["indices"]["componentType"], 1)] = part(s["values"], a["componentType"], k).reshape(-1, k)
    return x if k > 1 else x.ravel()


def image(d, b, i=0):
    v = d["bufferViews"][d["images"][i]["bufferView"]]
    o = v.get("byteOffset", 0)
    return Image.open(io.BytesIO(bytes(b[o : o + v["byteLength"]])))


class Writer:
    """append accessors / views to an existing document"""

    def __init__(self, d, b):
        self.d, self.b = d, b
        self.nothing = {}  # bytes per row, bytes -> view of zeros

    def view(self, data, target=None):
        while len(self.b) % 4:
            self.b.append(0)
        v = {"buffer": 0, "byteOffset": len(self.b), "byteLength": len(data)}
        if target:
            v["target"] = target
        self.b.extend(data)
        self.d["bufferViews"].append(v)
        return len(self.d["bufferViews"]) - 1

    def accessor(self, x, typ, target=None, mm=False):
        x = np.ascontiguousarray(x)
        ct = {v: k for k, v in COMPONENTS.items()}[{"float32": "<f4", "uint32": "<u4", "uint8": "u1", "uint16": "<u2"}[x.dtype.name]]
        a = {"bufferView": self.view(x.tobytes(), target), "componentType": ct, "count": x.size // SIZES[typ], "type": typ}
        if mm:
            y = x.reshape(-1, SIZES[typ])
            a.update(min=y.min(0).tolist(), max=y.max(0).tolist())
        self.d["accessors"].append(a)
        return len(self.d["accessors"]) - 1

    def sparse(self, where, x, count, typ):
        """an accessor of zeros but for x (float32) at the rows `where` (rising).
        glTF lets a file leave out the zeros and offsets of 0, but F3D (VTK) then refuses to open it: both are written out, the zeros once for all"""
        row = 4 * SIZES[typ]
        size = row, row * int(count)
        if size not in self.nothing:
            self.nothing[size] = self.view(bytes(size[1]), 34962)
            self.d["bufferViews"][-1]["byteStride"] = row
        a = {"bufferView": self.nothing[size], "byteOffset": 0, "componentType": 5126, "count": int(count), "type": typ}
        if len(where):
            rows = where.astype("<u2" if count <= 65535 else "<u4")
            a["sparse"] = {
                "count": len(where),
                "indices": {"bufferView": self.view(rows.tobytes()), "byteOffset": 0, "componentType": 5123 if count <= 65535 else 5125},
                "values": {"bufferView": self.view(np.ascontiguousarray(x, "<f4").tobytes()), "byteOffset": 0},
            }
        self.d["accessors"].append(a)
        return len(self.d["accessors"]) - 1

    def png(self, im):
        f = io.BytesIO()
        im.save(f, "PNG")
        self.d["images"].append({"mimeType": "image/png", "bufferView": self.view(f.getvalue())})
        self.d["textures"].append({"source": len(self.d["images"]) - 1})
        return len(self.d["textures"]) - 1

    def save(self, p):
        for m in self.d["meshes"]:
            for i, q in enumerate(m["primitives"]):
                size = lambda a: self.d["accessors"][a]["count"]
                points = size(q["attributes"]["POSITION"])
                if wrong := {k for t in [q["attributes"], *q.get("targets", [])] for k, a in t.items() if size(a) != points}:
                    raise ValueError(f"mesh {m.get('name')}, part {i}: {', '.join(sorted(wrong))} not for every point")
        while len(self.b) % 4:
            self.b.append(0)
        self.d["buffers"][0] = {"byteLength": len(self.b)}
        j = json.dumps(self.d, separators=(",", ":")).encode()
        j += b" " * (-len(j) % 4)
        with open(p, "wb") as f:
            f.write(
                struct.pack("<4sII", b"glTF", 2, 28 + len(j) + len(self.b))
                + struct.pack("<I4s", len(j), b"JSON")
                + j
                + struct.pack("<I4s", len(self.b), b"BIN\0")
                + bytes(self.b)
            )
