"""
glb_model.py - reads a .glb with flat (untextured) materials, keeping each material's colour.

load_glb() applies the node transforms, turns the model by rot_y degrees, scales it so that its
length (axis 'z') or height (axis 'y') equals `target`, centres it and puts its bottom at y = 0.
Returns (parts, (width, height, length)). Parts with the same colour are merged.
"""
import functools
import json
import math
import struct

FORMATS = {5120: "b", 5121: "B", 5122: "h", 5123: "H", 5125: "I", 5126: "f"}
COUNTS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}


def _read(doc, blob, index):
    acc = doc["accessors"][index]
    view = doc["bufferViews"][acc["bufferView"]]
    fmt = "<" + FORMATS[acc["componentType"]] * COUNTS[acc["type"]]
    stride = view.get("byteStride") or struct.calcsize(fmt)
    start = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
    return [struct.unpack_from(fmt, blob, start + i * stride) for i in range(acc["count"])]


def _rotate(q, v):
    x, y, z, w = q
    tx, ty, tz = 2 * (y * v[2] - z * v[1]), 2 * (z * v[0] - x * v[2]), 2 * (x * v[1] - y * v[0])
    return (v[0] + w * tx + y * tz - z * ty,
            v[1] + w * ty + z * tx - x * tz,
            v[2] + w * tz + x * ty - y * tx)


def _srgb(c):
    """glTF stores colours as linear values; convert them to what a model viewer shows."""
    return 12.92 * c if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055


@functools.lru_cache(maxsize=None)
def load_glb(path, rot_y, axis, target):
    with open(path, "rb") as f:
        data = f.read()
    if data[:4] != b"glTF":
        raise ValueError("not a .glb file")
    json_len = struct.unpack_from("<I", data, 12)[0]
    doc = json.loads(data[20:20 + json_len])
    if doc.get("images"):
        raise ValueError("this loader does not handle image textures")
    blob = data[20 + json_len + 8:]
    nodes = doc["nodes"]
    parent = {c: i for i, n in enumerate(nodes) for c in n.get("children", [])}
    cos, sin = math.cos(math.radians(rot_y)), math.sin(math.radians(rot_y))

    def place(v, index, is_normal):
        while index is not None:
            n = nodes[index]
            s = n.get("scale", (1, 1, 1))
            v = tuple(v[i] / s[i] if is_normal else v[i] * s[i] for i in range(3))
            v = _rotate(n.get("rotation", (0, 0, 0, 1)), v)
            if not is_normal:
                t = n.get("translation", (0, 0, 0))
                v = tuple(v[i] + t[i] for i in range(3))
            index = parent.get(index)
        x, y, z = -v[0], v[1], v[2]                       # glTF is right-handed, Ursina is left-handed
        v = (x * cos + z * sin, y, -x * sin + z * cos)
        if is_normal:
            length = math.sqrt(sum(c * c for c in v)) or 1.0
            v = tuple(c / length for c in v)
        return v

    groups = {}
    for index, node in enumerate(nodes):
        if "mesh" not in node:
            continue
        for prim in doc["meshes"][node["mesh"]]["primitives"]:
            if prim.get("mode", 4) != 4:
                continue
            mat = doc["materials"][prim["material"]] if "material" in prim else {}
            r, g, b, a = mat.get("pbrMetallicRoughness", {}).get("baseColorFactor", (1, 1, 1, 1))
            rgba = (_srgb(r), _srgb(g), _srgb(b), a)
            body = mat.get("name") == "car_body"           # the part that gets another player's colour
            part = groups.setdefault((rgba, body), {"color": rgba, "body": body,
                                                    "vertices": [], "normals": [], "triangles": []})
            verts = [place(v, index, False) for v in _read(doc, blob, prim["attributes"]["POSITION"])]
            norms = [place(v, index, True) for v in _read(doc, blob, prim["attributes"]["NORMAL"])]
            order = ([i[0] for i in _read(doc, blob, prim["indices"])] if "indices" in prim
                     else range(len(verts)))
            base = len(part["vertices"])
            part["vertices"] += verts
            part["normals"] += norms
            part["triangles"] += [base + i for i in order]

    parts = list(groups.values())
    points = [v for p in parts for v in p["vertices"]]
    lo = [min(v[i] for v in points) for i in range(3)]
    hi = [max(v[i] for v in points) for i in range(3)]
    size = [hi[i] - lo[i] for i in range(3)]
    scale = target / size[2 if axis == "z" else 1]
    offset = ((lo[0] + hi[0]) / 2, lo[1], (lo[2] + hi[2]) / 2)
    for p in parts:
        p["vertices"] = [tuple((v[i] - offset[i]) * scale for i in range(3)) for v in p["vertices"]]
    return parts, tuple(s * scale for s in size)
